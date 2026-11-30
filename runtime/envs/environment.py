"""Optional tabletop workspace; task coordinates are relative to its top.

Keeping the work surface at z=0 preserves task reset poses and soft-body rest
nodes. Planners rebase targets and obstacles to the actual robot mount pose.
"""

from dataclasses import asdict, dataclass
from math import isfinite
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


@dataclass
class TabletopCfg:
    table_height_m: float = 0.75
    table_size_m: tuple[float, float, float] = (1.2, 1.3, 0.04)
    table_center_xy: tuple[float, float] = (0.78, 0.0)
    # A freestanding mount beside the near X edge, 12 cm below the worktop.
    # None preserves the robot's authored position for legacy recordings.
    robot_base_position: tuple[float, float, float] | None = (0.0, 0.0, -0.12)
    robot_stand_size_xy: tuple[float, float] = (0.24, 0.28)
    wood_surface: bool = True
    # Full furniture visual in meters/Z-up, centered in XY, top at z=0.
    table_visual_usd: str | None = None
    # Optional size for a visual-only table asset.  This lets a task keep a
    # small collision work area while showing the complete kitchen counter.
    visual_table_size_m: tuple[float, float, float] | None = None
    ground_visible: bool = True
    background_usd: str | None = "assets/scenes/kitchen/background.usda"
    # The downloaded background is authored with its floor at z=0.
    background_position: tuple[float, float, float] | None = None
    background_rotation_xyzw: tuple[float, float, float, float] = (0, 0, 0, 1)
    background_scale: tuple[float, float, float] = (1, 1, 1)

    def apply(self, scene):
        import isaaclab.sim as sim_utils
        from isaaclab.assets import AssetBaseCfg

        background_position = (
            (0.0, 0.0, -self.table_height_m)
            if self.background_position is None
            else self.background_position
        )
        vectors = [
            (self.table_size_m, 3),
            (self.table_center_xy, 2),
            (background_position, 3),
            (self.background_rotation_xyzw, 4),
            (self.background_scale, 3),
            (self.robot_stand_size_xy, 2),
        ]
        if self.robot_base_position is not None:
            vectors.append((self.robot_base_position, 3))
        for vector, length in vectors:
            if len(vector) != length:
                raise ValueError(
                    f"Expected an environment vector with {length} components"
                )
        values = (
            self.table_height_m,
            *self.table_size_m,
            *((self.visual_table_size_m or self.table_size_m)),
            *self.table_center_xy,
            *background_position,
            *self.background_rotation_xyzw,
            *self.background_scale,
            *self.robot_stand_size_xy,
            *(self.robot_base_position or ()),
        )
        if not all(isfinite(v) for v in values):
            raise ValueError("Environment transforms and dimensions must be finite")
        if (
            min(self.table_size_m) <= 0
            or self.table_height_m <= self.table_size_m[2]
            or min(self.background_scale) <= 0
            or min(self.robot_stand_size_xy) <= 0
        ):
            raise ValueError(
                "Table dimensions/scales must be positive; height must exceed thickness"
            )
        if abs(sum(v * v for v in self.background_rotation_xyzw) - 1) > 1e-5:
            raise ValueError("Background rotation must be a unit xyzw quaternion")
        if self.robot_base_position is not None:
            if not -self.table_height_m < self.robot_base_position[2] <= 0:
                raise ValueError(
                    "Robot stand must rise above the floor and end at or below the worktop"
                )
            # Reject a stand that intersects the worktop footprint.
            separation = [
                abs(self.robot_base_position[i] - self.table_center_xy[i])
                - (self.robot_stand_size_xy[i] + self.table_size_m[i]) / 2
                for i in range(2)
            ]
            if max(separation) < 0.02:
                raise ValueError(
                    "Keep at least 2 cm between the robot stand and table footprints"
                )
        visual_paths = {}
        for label, value in (
            ("Background", self.background_usd),
            ("Table", self.table_visual_usd),
        ):
            if not value:
                continue
            path = Path(value).expanduser()
            if not path.is_absolute():
                path = ROOT / path
            if not path.is_file():
                raise FileNotFoundError(f"{label} visual USD not found: {path}")
            # A disabled RigidBodyAPI can still become a Newton body without a
            # joint. Reject authored bodies rather than creating invalid solver
            # topology on a visual background.
            from pxr import Usd, UsdPhysics

            stage = Usd.Stage.Open(str(path))
            if any(
                prim.HasAPI(UsdPhysics.RigidBodyAPI)
                or prim.HasAPI(UsdPhysics.ArticulationRootAPI)
                or (
                    prim.HasAPI(UsdPhysics.CollisionAPI)
                    and UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()
                )
                for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies())
            ):
                raise ValueError(
                    f"{label} USD must be visual-only, without bodies, articulations or enabled collisions"
                )
            visual_paths[label] = path
        background_path = visual_paths.get("Background")
        table_visual_path = visual_paths.get("Table")
        scene.ground.init_state.pos = (0, 0, -self.table_height_m)
        scene.ground.spawn.visible = self.ground_visible
        scene.table = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/Table",
            spawn=sim_utils.CuboidCfg(
                size=tuple(self.table_size_m),
                visible=not (self.wood_surface or table_visual_path),
                collision_props=sim_utils.UsdPhysicsCollisionCfg(),
                physics_material=sim_utils.RigidBodyMaterialCfg(
                    static_friction=1.0,
                    dynamic_friction=1.0,
                ),
                visual_material=sim_utils.PreviewSurfaceCfg(
                    diffuse_color=(0.48, 0.31, 0.17),
                    roughness=0.55,
                ),
            ),
            init_state=AssetBaseCfg.InitialStateCfg(
                pos=(*self.table_center_xy, -self.table_size_m[2] / 2),
            ),
        )
        scene.table_surface = (
            AssetBaseCfg(
                prim_path="{ENV_REGEX_NS}/TableSurface",
                spawn=sim_utils.UsdFileCfg(
                    usd_path=str(ROOT / "assets/scenes/wood_table/surface.usda"),
                    scale=tuple(self.visual_table_size_m or self.table_size_m),
                ),
                init_state=AssetBaseCfg.InitialStateCfg(
                    pos=(*self.table_center_xy, -self.table_size_m[2] / 2),
                ),
            )
            if self.wood_surface and table_visual_path is None
            else None
        )
        scene.robot_stand = None
        if self.robot_base_position is not None:
            scene.robot.init_state.pos = tuple(self.robot_base_position)
            height = self.robot_base_position[2] + self.table_height_m
            scene.robot_stand = AssetBaseCfg(
                prim_path="{ENV_REGEX_NS}/RobotStand",
                spawn=sim_utils.CuboidCfg(
                    size=(*self.robot_stand_size_xy, height),
                    collision_props=sim_utils.UsdPhysicsCollisionCfg(),
                    visual_material=sim_utils.PreviewSurfaceCfg(
                        diffuse_color=(0.16, 0.18, 0.20),
                        roughness=0.38,
                    ),
                ),
                init_state=AssetBaseCfg.InitialStateCfg(
                    pos=(
                        *self.robot_base_position[:2],
                        -self.table_height_m + height / 2,
                    ),
                ),
            )
        # Non-colliding legs are a single lightweight, generated USD visual.
        # The tabletop is the canonical physical and planner obstacle.
        scene.table_visual = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/TableLegs",
            spawn=sim_utils.UsdFileCfg(
                usd_path=str(ROOT / "assets/scenes/table_legs.usda"),
                scale=(
                    self.table_size_m[0],
                    self.table_size_m[1],
                    self.table_height_m - self.table_size_m[2],
                ),
            ),
            init_state=AssetBaseCfg.InitialStateCfg(
                pos=(*self.table_center_xy, -self.table_height_m),
            ),
        )
        if table_visual_path:
            scene.table_visual = AssetBaseCfg(
                prim_path="{ENV_REGEX_NS}/TableFurniture",
                spawn=sim_utils.UsdFileCfg(usd_path=str(table_visual_path)),
                init_state=AssetBaseCfg.InitialStateCfg(
                    pos=(*self.table_center_xy, 0.0)
                ),
            )
        scene.kitchen_background = (
            AssetBaseCfg(
                prim_path="{ENV_REGEX_NS}/KitchenBackground",
                spawn=sim_utils.UsdFileCfg(
                    usd_path=str(background_path),
                    scale=tuple(self.background_scale),
                ),
                init_state=AssetBaseCfg.InitialStateCfg(
                    pos=tuple(background_position),
                    rot=tuple(self.background_rotation_xyzw),
                ),
            )
            if background_path
            else None
        )

    def to_dict(self):
        values = asdict(self)
        if self.visual_table_size_m is None:
            values.pop("visual_table_size_m")
        return values

    @classmethod
    def from_dict(cls, values):
        """Missing mount settings identify recordings made before the side stand."""
        values = dict(values)
        if "robot_base_position" not in values:
            values.update(robot_base_position=None, wood_surface=False)
        return cls(**values)


def environment_preset(name):
    if name == "floor":
        return None
    if name == "tabletop":
        return TabletopCfg(background_usd=None)
    if name == "kitchen":
        return TabletopCfg()
    if name in {"kitchen_refined", "kitchen_refined_wood"}:
        white = name == "kitchen_refined"
        return TabletopCfg(
            table_size_m=(
                (0.75, 1.5, 0.025) if white else (0.657174647, 1.799647927, 0.04)
            ),
            table_center_xy=(0.555, 0.0) if white else (0.508587324, 0.0),
            wood_surface=not white,
            table_visual_usd=(
                "assets/scenes/white_stone_table/table_white_cloud.usda"
                if white
                else "assets/scenes/refined_table/table_visual.usda"
            ),
            ground_visible=False,
            background_usd="assets/scenes/refined_kitchen/scene.usda",
            background_position=(-2.6, 2.0, -0.75),
        )
    raise ValueError(f"Unknown environment: {name}")


def planning_floor_height(task):
    """Read the actual scene floor for local and websocket planners."""
    ground = getattr(getattr(getattr(task, "scene", None), "cfg", None), "ground", None)
    return float(ground.init_state.pos[2]) if ground is not None else 0.0
