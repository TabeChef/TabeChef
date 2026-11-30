"""Open a passive hinged box using annotated, link-bound contact targets."""

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from isaaclab.utils import configclass
from isaaclab_newton.physics import NewtonCfg, MJWarpSolverCfg
from isaaclab.sim import SimulationCfg
from .._base_task import BaseTask, BaseTaskCfg, BaseSceneCfg
from ..actor import ActorPhysicsCfg
from ..actor.physics import NewtonEnvironmentCfg
from ..actor import ArticulatedActor
from ..actor.assets import asset_properties
from skills.open_box import open_hinged_box

ROOT = Path(__file__).resolve().parents[2]
JOINT = "joint_part_00__part_01"
OBJECT_DIR = ROOT / "assets/objects/skill_task/hinged_box"
SOURCE = OBJECT_DIR / "object.usd"


@configclass
class SceneCfg(BaseSceneCfg):
    box = ArticulatedActor.scene_cfg(OBJECT_DIR)


@configclass
class TaskCfg(BaseTaskCfg):
    sim: SimulationCfg = SimulationCfg(
        dt=1 / 120, device="cuda:0", physics=NewtonCfg(solver_cfg=MJWarpSolverCfg())
    )
    scene: SceneCfg = SceneCfg(num_envs=1, env_spacing=2, replicate_physics=True)
    newton: NewtonEnvironmentCfg = NewtonEnvironmentCfg()
    initial_open_deg: float = 3.0
    contact_annotations: str = str(OBJECT_DIR / "property.json")
    contact_name: str = "contact_1"
    intermediate_contact_name: str = "contact_2"
    grasp_contact_name: str | None = "contact_4"
    target_open_deg: float | None = None
    handoff_open_deg: float = 6.5
    continuous_probe: bool = True
    xy_jitter_mm: float = 0.
    yaw_jitter_deg: float = 0.
    reset_sample: dict | None = None

    def __post_init__(self):
        super().__post_init__()
        info = asset_properties(OBJECT_DIR)
        if self.target_open_deg is None:
            self.target_open_deg = (
                info["upper_joint_deg"] - info["closed_joint_deg"] - 0.5
            )
        if (
            self.scene.num_envs != 1
            or not 0
            <= self.initial_open_deg
            < self.target_open_deg
            <= info["upper_joint_deg"] - info["closed_joint_deg"]
        ):
            raise ValueError(
                "Use one environment and an opening target inside the asset joint limits"
            )
        folder = OBJECT_DIR
        self.scene.box = ArticulatedActor.scene_cfg(folder, self.initial_open_deg)
        ranges = (self.xy_jitter_mm, self.yaw_jitter_deg)
        if not np.isfinite(ranges).all() or min(ranges) < 0:
            raise ValueError("OpenBox jitter ranges must be finite and nonnegative")
        state = self.scene.box.init_state
        nominal_position = np.asarray(state.pos)
        nominal_rotation = Rotation.from_quat(state.rot)
        xy = np.random.default_rng(self.seed).uniform(-self.xy_jitter_mm, self.xy_jitter_mm, 2)
        yaw_rng = np.random.default_rng(np.random.SeedSequence(self.seed, spawn_key=(1,)))
        yaw_offset = float(yaw_rng.uniform(-self.yaw_jitter_deg, self.yaw_jitter_deg))
        offset = np.r_[xy / 1000, 0.]
        state.pos = tuple(nominal_position + offset)
        if yaw_offset:
            state.rot = tuple((Rotation.from_euler("z", yaw_offset, degrees=True) * nominal_rotation).as_quat())
        self.reset_sample = dict(actor="box", seed=self.seed, nominal_m=nominal_position.tolist(),
                                 offset_m=offset.tolist(), yaw_offset_deg=yaw_offset)
        self.actor_physics = {
            "box": ActorPhysicsCfg.from_json(folder / "property.json", "*/Box/*"),
            "gel": ActorPhysicsCfg.from_json(
                ROOT / "assets/embodiments/franka/xensews_physics.json",
                "*/XenseWS/Collision/*",
            ),
        }
        self.robot.robot.spawn.usd_path = str(
            ROOT / "assets/embodiments/franka/franka_xensews_compliant.usda"
        )
        self.robot.curobo_yaml = str(
            ROOT / "assets/embodiments/franka/curobo_xensews_open.yml"
        )


class Task(BaseTask):
    cfg: TaskCfg
    def _reset_actors(self):
        self.container = self._actor_manager.articulations["box"]
        self.box = self.container.object
        self.base, self.lid = (self.container.links[n] for n in ("base", "lid"))
        self.landmarks = self.container.landmarks
        self.meshes = self.container.meshes
        self.source_path = self.container.source_path
        self.closed_joint_deg = self.landmarks["closed_joint_deg"]

        self.container.reset()
        pose = self.box.data.root_link_pose_w.torch[0].cpu().tolist()
        self.phase = "reset"
        self._planning_exclude_actors = set()
        self.metadata.update(
            task="open_box",
            asset_id="container",
            source=self.source_path.resolve().relative_to(Path(__file__).resolve().parents[2]).as_posix(),
            initial_open_deg=self.cfg.initial_open_deg,
            target_open_deg=self.cfg.target_open_deg,
            contact_annotations=self.cfg.contact_annotations,
            contacts=[
                self.cfg.contact_name,
                self.cfg.intermediate_contact_name,
                self.cfg.grasp_contact_name,
            ],
            source_sha256=self.landmarks["usd_sha256"],
            initial_closed_joint_deg=self.closed_joint_deg,
            base_fixed=bool(self.box.is_fixed_base),
            attachment=False,
            passive_hinge=True,
            position_randomization=dict(self.cfg.reset_sample, actual_reset_m=pose[:3]),
            box_reset_pose_xyzw=pose,
        )

    def angle_deg(self):
        return self.container.angle_deg()

    def _opened(self):
        goal = (
            self.cfg.handoff_open_deg
            if self.cfg.grasp_contact_name
            else self.cfg.target_open_deg
        )
        return self.angle_deg() >= goal

    def _play_once(self):
        """Run the complete contact sequence; BaseTask.move remains generic."""
        self.delay(120, force=True)
        self.container.load_annotations(self.cfg.contact_annotations)
        self.contact = self.container.point(self.cfg.contact_name)
        self.turn = self.container.point(self.cfg.intermediate_contact_name)
        grasp = self.container.point(self.cfg.grasp_contact_name) if self.cfg.grasp_contact_name else None
        return open_hinged_box(
            self, self.container, self.contact, self.turn, grasp,
            target_open_deg=self.cfg.target_open_deg,
            handoff_open_deg=self.cfg.handoff_open_deg,
        ) and self.final_check()

    def final_check(self, observation=None):
        return self.angle_deg() >= self.cfg.target_open_deg and (
            self.cfg.grasp_contact_name is None
            or self.metadata.get("grasp_verified", False)
        )

    def step_check(self, observation):
        from ..utils.skill import contact_guard
        reason = contact_guard(self)
        if reason:
            self.failures.add(reason)
        return not self.failures
