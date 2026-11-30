"""Franka task for force-gated cleaning of a fixed bowl with a soft sponge."""

from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
import isaaclab.sim as sim_utils
from isaaclab.utils import configclass
from isaaclab_newton.cloner import newton_builder_world_hook
from isaaclab_newton.physics import NewtonManager, NewtonCfg
from ..actor.physics import CoupledSoftBodyCfg
from .._base_task import BaseTask, BaseSceneCfg
from ..grasp_classify import TaskCfg as GraspCfg, Task as GraspTask
from ..actor import SoftActor, SoftActorCfg
from ..actor import ActorPhysicsCfg
from ..actor.assets import asset_properties
from ..utils.transforms import Pose
from ..utils.stains import (
    SurfaceProjector,
    make_stain_set,
    author_stain,
    update_stain,
    ForceGatedInk,
)

ROOT = Path(__file__).resolve().parents[2]
ASSET = ROOT / "assets/objects/skill_task/clean_bowl"
BOWL_ASSET = ROOT / "assets/objects/skill_task/bowl"
BOWL_POS = np.array([0.45, 0.12, 0.001])
SPONGE_POS = np.array([0.38, -0.14, 0.031])
CLOSE_EYE = (0.72, -0.20, 0.35)
CLOSE_LOOKAT = (0.46, 0.10, 0.075)


def source_mesh(path):
    """Read the first non-collider mesh and triangulate its polygons."""
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(path))
    prim = next(
        p
        for p in stage.Traverse(Usd.TraverseInstanceProxies())
        if p.IsA(UsdGeom.Mesh) and "Collider" not in str(p.GetPath())
    )
    mesh = UsdGeom.Mesh(prim)
    matrix = np.asarray(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0))
    vertices = np.asarray(mesh.GetPointsAttr().Get()) @ matrix[:3, :3] + matrix[3, :3]
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
    indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
    faces, offset = [], 0
    for count in counts:
        polygon = indices[offset : offset + count]
        faces.extend(
            [polygon[0], polygon[i], polygon[i + 1]] for i in range(1, count - 1)
        )
        offset += count
    return stage, mesh, vertices, np.asarray(faces, dtype=np.int32)


class InkSensor:
    """Legacy geometry-only sensor retained for unit tests and asset preparation."""

    def __init__(self, positions, radius=0.007, dwell=0.06):
        self.positions = np.asarray(positions)
        self.radius, self.dwell = radius, dwell
        self.exposure = np.zeros(len(positions))

    @property
    def opacity(self):
        return np.clip(1 - self.exposure / self.dwell, 0, 1)

    def update(self, contacts, dt):
        if len(contacts):
            distance = np.linalg.norm(self.positions[:, None] - contacts[None], axis=-1)
            self.exposure += (distance.min(axis=1) <= self.radius) * dt


@configclass
class SceneCfg(BaseSceneCfg):
    bowl = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/bowl",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(BOWL_ASSET / "object.usd"),
            rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(kinematic_enabled=True),
            mass_props=sim_utils.MassCfg(mass=0.5),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=tuple(BOWL_POS)),
    )
    pedestal = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Pedestal",
        spawn=sim_utils.CuboidCfg(
            size=(0.065, 0.045, 0.03),
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.2, 0.25, 0.3)),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.38, -0.14, 0.015)),
    )
    sponge_visual = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Sponge",
        spawn=sim_utils.UsdFileCfg(usd_path=str(ASSET / "sponge_visual.usda")),
        init_state=AssetBaseCfg.InitialStateCfg(pos=tuple(SPONGE_POS)),
    )


@configclass
class TaskCfg(GraspCfg):
    sim: sim_utils.SimulationCfg = sim_utils.SimulationCfg(
        dt=1 / 120,
        device="cuda:0",
        physics=NewtonCfg(num_substeps=10, solver_cfg=CoupledSoftBodyCfg()),
    )
    scene: SceneCfg = SceneCfg(num_envs=1, env_spacing=2.0)
    stain_region: str = "curve"
    stain_seed: int = 7
    stain_count: int | None = None
    gripper_indent_m: float = 0.002
    force_threshold_min_n: float = 0.3
    force_threshold_max_n: float = 0.9
    wipe_duration_s: float | None = None
    max_cleaning_cycles: int = 3
    observe_duration_s: float = 0.5
    wipe_target_force_n: float | None = None
    max_wipe_indent_m: float = 0.004

    def __post_init__(self):
        super().__post_init__()
        # Keep asset loading in the common actor/property pipeline, as in open_box.
        asset_properties(BOWL_ASSET)
        self.actor_physics = {
            "bowl": ActorPhysicsCfg.from_json(BOWL_ASSET / "property.json", "*/bowl/*"),
        }
        self.robot.robot.spawn.usd_path = str(
            ROOT / "assets/embodiments/franka/franka_xensews_compliant.usda"
        )
        if self.stain_region not in ("bottom", "curve"):
            raise ValueError("Use bottom or curve")
        if self.stain_count is None:
            self.stain_count = int(
                np.random.default_rng(self.stain_seed).integers(1, 4)
            )
        if self.stain_count not in (1, 2, 3):
            raise ValueError("Use one to three stain clumps")
        if self.max_cleaning_cycles not in (1, 2, 3):
            raise ValueError("Use at most three wiping cycles")
        if self.wipe_duration_s is None:
            self.wipe_duration_s = 1.5 if self.stain_region == "bottom" else 1.0
        if self.wipe_target_force_n is not None and self.wipe_target_force_n <= 0:
            raise ValueError("Target normal force must be positive")
        if (
            not 0 < self.force_threshold_min_n <= self.force_threshold_max_n
            or self.wipe_duration_s <= 0
        ):
            raise ValueError(
                "Require positive ordered force thresholds and wipe duration"
            )


class Task(BaseTask):
    def _move_ee(self, pose, phase):
        from ..utils.skill import follow
        # CuRobo is still the planner; the shared continuous servo refines arrival.
        self.move(self.atom.move_to_pose(pose), tag=phase)
        return self.move(follow(self, pose, timeout=6., linear_limit=.025, angular_limit=.15), tag=phase)

    def __init__(self, cfg, **kwargs):
        self.sponge = SoftActor(
            self,
            SoftActorCfg(
                name="sponge",
                object_cfg=cfg.scene.sponge_visual,
                mesh_path=ASSET / "sponge_mesh.npz",
                density_kg_m3=80.0,
                young_modulus_pa=20000.0,
                poisson_ratio=0.3,
                particle_radius_m=0.0005,
            ),
        )
        with newton_builder_world_hook(self._add_sponge):
            super().__init__(cfg, **kwargs)
        _, _, v, f = source_mesh(BOWL_ASSET / "object.usd")
        bowl_position = np.array(cfg.scene.bowl.init_state.pos)
        self.projector = SurfaceProjector(v + bowl_position, f)
        # Generate locally, then translate all surface samples to the bowl location.
        self.stain = make_stain_set(
            SurfaceProjector(v, f), cfg.stain_seed, cfg.stain_region, cfg.stain_count
        )
        for key in ("positions", "patches", "spot_centres"):
            self.stain[key] += bowl_position
        self.stain_camera_visible = self.projector.visible_from(
            CLOSE_EYE, self.stain["positions"]
        )
        if not self.stain_camera_visible.all():
            raise ValueError("Stain must be visible from the recording camera")
        self.press_id = 0
        self.active_spot_id = -1
        self.ink = ForceGatedInk(
            self.stain["positions"],
            self.stain["darkness"],
            minimum_n=cfg.force_threshold_min_n,
            maximum_n=cfg.force_threshold_max_n,
            spot_ids=self.stain["spot_ids"],
            max_per_spot=2,
        )
        self.force_reader = None
        self.total_normal_force_n = 0.0
        self.peak_total_normal_force_n = 0.0
        self.stain_attrs = author_stain(self.scene.stage, self.stain)
        self.size = self.sponge._rest.max(0) - self.sponge._rest.min(0)
        self.phase = "reset"

    def _add_sponge(self, builder, world, position, orientation):
        if world != 0:
            raise ValueError("clean_bowl supports one environment")
        self.sponge.add_to_builder(builder)

    def _register_scene_actors(self):
        super()._register_scene_actors()
        self._actor_manager.add_soft_actor(self.sponge)

    def _reset_actors(self):
        self.sponge.reset()
        self._planning_exclude_actors = {"sponge"}
        self.lift_height = 0.0
        self.grasped = False
        self.peak_deformation = 0.0
        self.min_volume_ratio = 1.0
        self.contact_count = 0
        self.max_grasp_slip = 0.0
        if self._xense_manager is not None:
            self._xense_manager.set_target_actor("sponge")
        self.metadata.update(
            attachment=False,
            pinned_particles=False,
            physics="Newton MuJoCo/VBD two-way coupling",
        )

    def reset(self, *, replay=False):
        obs = super().reset(replay=replay)
        self.ink.reset()
        self.press_id = 0
        self.active_spot_id = -1
        self.total_normal_force_n = 0.0
        self.peak_total_normal_force_n = 0.0
        update_stain(self.stain_attrs, self.ink.opacity)
        model = NewtonManager.get_model()
        self.bowl_shapes = np.array(
            [i for i, n in enumerate(model.shape_label) if "/bowl/" in n], np.int32
        )
        if not replay:
            from ..sensors.vbd_contact_force import VBDContactForceReader

            self.force_reader = VBDContactForceReader(NewtonManager._solver)
        self.rest_det = np.linalg.det(
            self.sponge._rest[self.sponge.mesh["tets"][:, 1:]]
            - self.sponge._rest[self.sponge.mesh["tets"][:, :1]]
        )
        return obs

    def _on_step(self):
        q = self.sponge.nodes()
        t = self.sponge.mesh["tets"]
        self.min_volume_ratio = min(
            self.min_volume_ratio,
            float((np.linalg.det(q[t[:, 1:]] - q[t[:, :1]]) / self.rest_det).min()),
        )
        self.peak_deformation = max(
            self.peak_deformation,
            self.sponge.deformation_metrics()["max_nonrigid_displacement_m"],
        )
        if not np.isfinite(q).all():
            raise RuntimeError("Nonfinite sponge nodes")
        if self.min_volume_ratio <= 0:
            raise RuntimeError("Inverted sponge tetrahedron")
        if self.grasped and hasattr(self, "inhand"):
            expected = (
                self._robot_manager.get_ee_pose().to_transformation_matrix()
                @ self.grasp_reference.to_transformation_matrix()
            )
            slip = float(np.linalg.norm(self.sponge.get_pose().p - expected[:3, 3]))
            self.max_grasp_slip = max(self.max_grasp_slip, slip)
            if slip > 0.025:
                raise RuntimeError("Sponge slipped out of the physical grasp")
        if self.force_reader is not None:
            points, forces = self.force_reader.read(NewtonManager.get_solver_dt())
            self.contact_count += int((forces > 0).sum())
            self.total_normal_force_n = float(forces.sum())
            self.peak_total_normal_force_n = max(
                self.peak_total_normal_force_n, self.total_normal_force_n
            )
            self.ink.update(
                points,
                forces,
                self.cfg.sim.dt,
                tool_position=self.sponge.get_pose().p,
                surface_normal=getattr(
                    self, "surface_normal", np.array([0.0, 0.0, 1.0])
                ),
                separated=self.force_reader.separated,
            )
        update_stain(self.stain_attrs, self.ink.opacity)

    def pre_move(self):
        self.delay(120, force=True)
        self.initial = self.sponge.get_pose().p.copy()
        center = self.initial + np.array([0, 0, self.size[2] * 0.72])
        grasp = Pose(center, (0, 1, 0, 0))
        ee = self._robot_manager.gripper_center_to_ee(grasp)
        self.phase = "open"
        if not self.move(self.atom.open_gripper(1.0), tag="open"):
            return False
        self.phase = "pregrasp"
        if not self._move_ee(ee.add_bias((0, 0, 0.10), coord="world"), "pregrasp"):
            return False
        self.phase = "approach"
        if not self._move_ee(ee, "approach"):
            return False
        self.phase = "grasp"
        width = self.size[1]
        percent = (
            width / 2 + 0.000486 - self.cfg.gripper_indent_m
        ) / self._robot_manager.gripper_max_qpos
        if not self.move(
            self.atom.close_gripper(percent, gripper_steps=240), tag="grasp"
        ):
            return False
        self.delay(120, force=True)
        self.phase = "lift"
        if not self._move_ee(ee.add_bias((0, 0, 0.12), coord="world"), "lift"):
            return False
        self.lift_height = float(self.sponge.get_pose().p[2] - self.initial[2])
        self.grasped = self.lift_height > 0.06
        self.metadata["lift_height_m"] = self.lift_height
        if not self.grasped:
            self.metadata["failure"] = "Sponge did not physically lift"
            return False
        self.inhand = self.sponge.get_pose().rebase(self._robot_manager.get_ee_pose())
        self.grasp_reference = self.inhand.clone()
        return True

    def _object_target(self, position, rotation):
        pose = Pose(position, Rotation.from_matrix(rotation).as_quat()[[3, 0, 1, 2]])
        # Object = EE * inhand. Command the corresponding actual EE pose.
        matrix = pose.to_transformation_matrix() @ np.linalg.inv(
            self.inhand.to_transformation_matrix()
        )
        return Pose.from_matrix(matrix)

    def _stain_frame(self, spot):
        mask = self.stain["spot_ids"] == spot
        weights = self.ink.opacity[mask]
        centre = (self.stain["positions"][mask] * weights[:, None]).sum(0) / max(
            weights.sum(), 1e-9
        )
        point, n = self.projector.sample(*centre[:2])
        n = self.stain["normals"][mask].mean(0)
        n /= np.linalg.norm(n)
        x = np.array([1.0, 0.0, 0.0])
        x -= n * np.dot(x, n)
        x /= np.linalg.norm(x)
        y = np.cross(n, x)
        rotation = np.column_stack([x, y, n])
        if self.cfg.stain_region == "bottom":
            rotation = rotation @ Rotation.from_euler("y", 45, degrees=True).as_matrix()
            point = point - rotation[:, 0] * (self.size[0] / 2)
        return point, n, x, y, rotation

    def _play_once(self):
        if not self.grasped:
            return False
        point, n, x, y, rotation = self._stain_frame(0)
        self.surface_normal = n.copy()
        self.phase = "transfer"
        if not self._move_ee(
            self._object_target(point + n * 0.07, rotation), "transfer"
        ):
            return False
        self.metadata.update(
            observations=[],
            force_targets=[],
            bowl_fixed=True,
            stain_count=self.stain["spot_count"],
            stain_camera_visible=self.stain_camera_visible.tolist(),
            max_total_wipes=self.cfg.max_cleaning_cycles,
            max_wipes_per_spot=2,
        )
        rng = np.random.default_rng(self.cfg.stain_seed + 2027)
        for cycle in range(self.cfg.max_cleaning_cycles):
            means = np.array(
                [
                    self.ink.opacity[self.stain["spot_ids"] == s].mean()
                    for s in range(self.stain["spot_count"])
                ]
            )
            dirty = means > 1e-6
            if not dirty.any():
                break
            if np.any(dirty & (self.ink.spot_attempts >= 2)):
                self.metadata["budget_stop"] = (
                    "A remaining spot has reached its two-wipe limit"
                )
                break
            candidates = np.flatnonzero(dirty & (self.ink.spot_attempts < 2))
            partial = candidates[self.ink.spot_attempts[candidates] > 0]
            spot = (
                int(partial[np.argmax(means[partial])])
                if len(partial)
                else int(candidates[np.argmax(means[candidates])])
            )
            self.press_id = cycle + 1
            self.active_spot_id = spot
            point, n, x, y, rotation = self._stain_frame(spot)
            self.surface_normal = n.copy()
            if self.cfg.wipe_target_force_n is not None:
                target_force = self.cfg.wipe_target_force_n
            elif (
                self.stain["spot_count"] == 1
                and self.ink.spot_attempts[spot] == 0
                and rng.random() < 0.65
            ):
                target_force = float(rng.uniform(0.85, 1.35))
            else:
                target_force = float(rng.uniform(2.1, 2.7))
            self.metadata["force_targets"].append(
                {"wipe": self.press_id, "spot": spot, "target_n": target_force}
            )
            self.phase = "approach_stain"
            if not self._servo_move(
                self._object_target(point + n * 0.04, rotation), 6.0
            ):
                return False
            self.phase = "press"
            if not self._servo_move(
                self._object_target(point + n * 0.0003, rotation),
                3.0,
                linear_limit=0.035,
            ):
                return False
            self.phase = "wipe"
            from ..utils.skill import wipe
            self.move(wipe(self,
                target_source=lambda offset:self._object_target(point+offset,rotation),
                duration=self.cfg.wipe_duration_s,target_force_n=target_force,
                force_reader=lambda obs:self.total_normal_force_n,
                normal=n,tangent=x,max_indent_m=self.cfg.max_wipe_indent_m),tag='wipe')
            self.phase = "lift_to_observe"
            # This inspection position clears the camera rays to all 1-3 spots.
            if not self._servo_move(
                self._object_target(np.array([0.34, -0.08, 0.18]), rotation),
                6.0,
                linear_limit=0.07,
            ):
                return False
            self.phase = "observe"
            self.delay(round(self.cfg.observe_duration_s / self.cfg.sim.dt), force=True)
            self.metadata["observations"].append(
                {
                    "step": self.step_count,
                    "press_id": self.press_id,
                    "remaining_intensity": self.ink.opacity.tolist(),
                    "event_count": len(self.ink.events),
                    "spot_attempts": self.ink.spot_attempts.tolist(),
                }
            )
            if (self.ink.opacity <= 1e-6).all():
                break
            self.inhand = self.sponge.get_pose().rebase(
                self._robot_manager.get_ee_pose()
            )
            self.metadata["observations"][-1][
                "observed_inhand_pose"
            ] = self.inhand.tolist()
        self.metadata.update(
            cleaned=int((self.ink.opacity <= 1e-6).sum()),
            total=len(self.ink.opacity),
            min_volume_ratio=self.min_volume_ratio,
            peak_nonrigid_displacement_m=self.peak_deformation,
            bowl_particle_contacts=self.contact_count,
            max_grasp_slip_m=self.max_grasp_slip,
            peak_total_normal_force_n=self.peak_total_normal_force_n,
            stain_force_threshold_n=self.ink.threshold_n.tolist(),
            stain_peak_press_load_n=self.ink.peak_force_n.tolist(),
            wipe_duration_s=self.cfg.wipe_duration_s,
            spot_attempts=self.ink.spot_attempts.tolist(),
            contact_events=self.ink.events,
            minimum_fade_force_ratio=(
                float(self.ink.minimum_fade_force_ratio)
                if np.isfinite(self.ink.minimum_fade_force_ratio)
                else None
            ),
        )
        return self.final_check()

    def _servo_move(self, target, timeout, linear_limit=.06):
        from ..utils.skill import follow
        return self.move(follow(self, target, timeout=timeout,
            linear_limit=linear_limit, angular_limit=.25, velocity_limit=.5),tag=self.phase)

    def step_check(self, observation):
        return not self.failures and self.min_volume_ratio > 0 and self.max_grasp_slip < .025

    def _get_observations(self):
        obs = super()._get_observations()
        if hasattr(self, "ink"):
            obs["clean_bowl"] = {
                "remaining_opacity": self.ink.opacity.copy(),
                "stain_positions_w": self.stain["positions"].copy(),
                "sponge_nodes_w": self.sponge.nodes(),
                "local_normal_force_n": self.ink.local_force_n.copy(),
                "force_threshold_n": self.ink.threshold_n.copy(),
            }
        return obs

    def final_check(self, observation=None):
        return bool(
            self.grasped
            and (self.ink.opacity <= 1e-6).all()
            and self.min_volume_ratio > 0
            and self.max_grasp_slip < 0.015
            and self.press_id <= 3
            and len(self.ink.events) <= 3
            and (self.ink.spot_attempts <= 2).all()
        )
