"""Tactile-free Isaac Lab task framework derived from UniVTAC's BaseTask."""

from __future__ import annotations

from dataclasses import asdict
from contextlib import nullcontext
from typing import Any

import numpy as np
import torch
import isaaclab.sim as sim_utils
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sim import SimulationCfg, SimulationContext
from isaaclab.utils import configclass, instantiate
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg

from .robot.robot import RobotManager
from .robot.robot_cfg import RobotCfg, create_franka_robot
from .sensors.tactile import TactileNotImplementedError
from .sensors.xense import XenseSensorBundle, XenseTactileCfg, XenseTactileManager
from .actor import Actor, ActorManager
from .utils import Atom, Pose
from .actor.physics import ActorPhysicsCfg, NewtonEnvironmentCfg
from .utils.contacts import ContactMonitor, ContactMonitorCfg
from .utils.motion import MotionCfg
from .utils.paths import ASSETS_ROOT
from .environment import TabletopCfg
from .scene_view import KITCHEN_DOME_COLOR, KITCHEN_DOME_INTENSITY


@configclass
class BaseSceneCfg(InteractiveSceneCfg):
    """Common scene assets; task configs add rigid actors as fields."""

    ground = AssetBaseCfg(
        prim_path="/World/defaultGroundPlane",
        spawn=sim_utils.GroundPlaneCfg(usd_path=str(ASSETS_ROOT / "scenes/collection_ground.usda")),
    )
    light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(intensity=KITCHEN_DOME_INTENSITY, color=KITCHEN_DOME_COLOR),
    )
    robot: ArticulationCfg = create_franka_robot().robot
    # Optional environment assets are declared here so fixed colliders also
    # participate in Actor registration and both planning backends.
    table: AssetBaseCfg | None = None
    table_visual: AssetBaseCfg | None = None
    table_surface: AssetBaseCfg | None = None
    robot_stand: AssetBaseCfg | None = None
    kitchen_background: AssetBaseCfg | None = None


@configclass
class BaseTaskCfg:
    sim: SimulationCfg = SimulationCfg(
        dt=1.0 / 120.0, render_interval=1, device="cuda:0"
    )
    scene: BaseSceneCfg = BaseSceneCfg(
        num_envs=1, env_spacing=2.0, replicate_physics=True
    )
    robot: RobotCfg = create_franka_robot()
    step_lim: int = 300
    include_tactile: bool = False
    # XenseWS is an SDK/FEM sensor coupled to rigid geometry.  It is opt-in so
    # all migrated rigid tasks keep their original dependency-free path.
    xense: XenseTactileCfg | None = None
    seed: int = 0
    actor_physics: dict[str, ActorPhysicsCfg] = {}
    newton: NewtonEnvironmentCfg | None = None
    contact_monitor: ContactMonitorCfg | None = None
    contact_motion: MotionCfg | None = None
    record_diagnostics: bool = False
    # Optional assembly constraints, registered after USD bodies are imported.
    newton_builder_hook: Any = None
    environment: TabletopCfg | None = None

    def __post_init__(self):
        if self.newton:
            self.newton.apply(self.sim)


class BaseTask:
    """Isaac Lab scene lifecycle with UniVTAC-compatible robot/actor managers."""

    cfg: BaseTaskCfg

    tactile_update_stride = 1

    def adaptive_close_gripper(self, *args, **kwargs):
        from .utils.skill import adaptive_close_gripper

        return adaptive_close_gripper(self, *args, **kwargs)

    def centerize_gripper(self, **kwargs):
        from .utils.skill import centerize_gripper

        return centerize_gripper(self, **kwargs)

    def follow(self, target, **kwargs):
        from .utils.skill import follow

        return follow(self, target, **kwargs)

    def probe(self, direction, **kwargs):
        from .utils.skill import probe

        return probe(self, direction, **kwargs)

    def __init__(
        self,
        cfg: BaseTaskCfg,
        sim: SimulationContext | None = None,
        xense_bundle: XenseSensorBundle | None = None,
    ):
        if cfg.include_tactile and cfg.xense is None:
            raise TactileNotImplementedError(
                "TacEx/UIPC tactile sensors are not migrated; configure an XenseTactileCfg instead."
            )
        self.cfg = cfg
        if cfg.newton:
            cfg.newton.apply(cfg.sim)
        self.sim = sim or SimulationContext(cfg.sim)
        self.device = torch.device(cfg.sim.device)
        # Select the backend payload on native Franka and its reference layers.
        from isaaclab_newton.physics import NewtonCfg

        if isinstance(cfg.sim.physics, NewtonCfg):
            from isaaclab_newton.sim.schemas import MujocoRigidBodyCfg

            if "Physics" in (cfg.robot.robot.spawn.variants or {}):
                cfg.robot.robot.spawn.variants["Physics"] = "mujoco"
            cfg.robot.robot.spawn.rigid_props = [
                cfg.robot.robot.spawn.rigid_props,
                MujocoRigidBodyCfg(gravcomp=1.0),
            ]
        # Keep the scene and manager configuration in sync when callers replace
        # the robot configuration on a task subclass.
        cfg.scene.robot = cfg.robot.robot
        if cfg.environment is not None:
            cfg.environment.apply(cfg.scene)
        scope = nullcontext()
        if cfg.actor_physics or cfg.newton_builder_hook is not None:
            if not isinstance(cfg.sim.physics, NewtonCfg):
                raise ValueError("Actor physics overrides require Newton")
            from isaaclab_newton.cloner import newton_builder_world_hook

            def configure_builder(builder, world, position, orientation):
                for properties in cfg.actor_physics.values():
                    properties.apply_builder(builder)
                if cfg.newton_builder_hook is not None:
                    cfg.newton_builder_hook(builder, world, position, orientation)

            scope = newton_builder_world_hook(configure_builder)
        with scope:
            self.scene: InteractiveScene = instantiate(cfg.scene)
        self._robot_manager = RobotManager(
            cfg.robot, self, robot=self.scene.articulations["robot"]
        )
        self._actor_manager = ActorManager(self)
        self._register_scene_actors()
        self._xense_manager: XenseTactileManager | None = None
        if cfg.xense is not None and cfg.xense.enabled:
            self._xense_manager = XenseTactileManager(
                self, cfg.xense, bundle=xense_bundle
            )
        self.atom = Atom(self)
        from .utils.skill import ContactFrame

        self.contact_frame = (
            ContactFrame(self, cfg.contact_motion or MotionCfg())
            if cfg.xense
            else None
        )
        self.step_count = 0
        self.take_action_cnt = 0
        self.eval_success = False
        self.plan_success = True
        self.metadata: dict[str, Any] = {}
        self.failures = set()
        self._step_observer = None
        self.rng = np.random.default_rng(cfg.seed)
        # Contact feedback is a shared Xense capability. Tasks get the
        # standard monitor/servo automatically; cfg fields remain optional
        # only for task-specific thresholds or target-shape filters.
        if cfg.xense is not None and cfg.xense.enabled:
            self.contacts = ContactMonitor(
                self, cfg.contact_monitor or ContactMonitorCfg()
            )
        else:
            self.contacts = None

    def _register_scene_actors(self) -> None:
        for name, value in vars(self.scene.cfg).items():
            if isinstance(value, ArticulationCfg) and name != "robot":
                from pathlib import Path

                path = Path(value.spawn.usd_path)
                if (
                    path.name == "object.usd"
                    and (path.parent / "property.json").is_file()
                ):
                    self._actor_manager.add_articulated(name, path.parent)
            if isinstance(value, RigidObjectCfg) and name not in {
                "ground",
                "light",
            }:
                self._actor_manager.actors[name] = Actor(
                    self,
                    cfg=self._actor_config(name, value),
                    object_instance=self.scene.rigid_objects[name],
                )
            elif type(value) is AssetBaseCfg and name not in {"ground", "light"}:
                from pxr import Usd, UsdPhysics
                from .actor import StaticActor

                path = value.prim_path.replace(
                    "{ENV_REGEX_NS}", self.scene.env_prim_paths[0]
                ).replace(self.scene.env_regex_ns, self.scene.env_prim_paths[0])
                prim = self.scene.stage.GetPrimAtPath(path)
                if prim and any(
                    p.HasAPI(UsdPhysics.CollisionAPI)
                    and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get()
                    for p in Usd.PrimRange(prim)
                ):
                    self._actor_manager.actors[name] = StaticActor(
                        self, cfg=self._actor_config(name, value)
                    )

    @staticmethod
    def _actor_config(name: str, object_cfg: RigidObjectCfg):
        from .actor.actor import ActorCfg

        return ActorCfg(name=name, object_cfg=object_cfg)

    def reset(self, *, replay: bool = False) -> dict[str, Any]:
        """Initialize state; recorded-state replay updates FK without a physics tick."""
        self.sim.reset()
        if self.cfg.actor_physics:
            from isaaclab_newton.physics import NewtonManager

            for properties in self.cfg.actor_physics.values():
                properties.apply_model(NewtonManager.get_model())
        self.scene.reset()
        robot = self._robot_manager.robot
        positions = robot.data.default_joint_pos.torch.clone()
        velocities = robot.data.default_joint_vel.torch.clone()
        robot.write_joint_position_to_sim_index(position=positions)
        robot.write_joint_velocity_to_sim_index(velocity=velocities)
        robot.set_joint_position_target(positions)
        robot.set_joint_velocity_target(torch.zeros_like(velocities))
        self._actor_manager.reset()
        self.scene.write_data_to_sim()
        if replay:
            self.sim.forward()
        else:
            self.sim.step(render=False)
        self.scene.update(self.cfg.sim.dt)
        self._update_actor_visuals()
        self._robot_manager.setup()
        if self._robot_manager.planner is not None:
            self._robot_manager.planner.reset()
        self.step_count = 0
        self.take_action_cnt = 0
        self.eval_success = False
        self.plan_success = True
        self.metadata = {}
        if self.cfg.actor_physics:
            self.metadata["physics"] = {
                name: asdict(properties)
                for name, properties in self.cfg.actor_physics.items()
            }
        if self.contacts:
            self.contacts.reset()
        if self.contact_frame:
            self.contact_frame.reset()
        if hasattr(self, "_reset_actors"):
            self._reset_actors()
        if self._xense_manager is not None:
            self._xense_manager.reset()
            self._tactile_sample_step = 0
        return self._get_observations()

    def step(self, qpos: torch.Tensor | None = None) -> dict[str, Any]:
        if qpos is not None:
            self._robot_manager.set_qpos(qpos)
        performance = getattr(self, "performance", None)
        if performance is None:
            self.scene.write_data_to_sim()
            self.sim.step(render=False)
            self.scene.update(self.cfg.sim.dt)
        else:
            with performance.measure("physics_and_scene"):
                self.scene.write_data_to_sim()
                self.sim.step(render=False)
                self.scene.update(self.cfg.sim.dt)
        if self.contacts:
            self.contacts.update()
        self._on_step()
        self._update_actor_visuals()
        if self._xense_manager is not None and (self.step_count + 1) % self.tactile_update_stride == 0:
            if performance is None:
                self._xense_manager.update()
            else:
                with performance.measure("tactile_update"):
                    self._xense_manager.update()
            self._tactile_sample_step = self.step_count + 1
        self.step_count += 1
        return self._get_observations()

    def take_action(self, action: torch.Tensor, action_type: str = "qpos"):
        if action_type == "qpos":
            self.take_action_cnt += 1
            return self.step(action)
        if action_type == "ee":
            target = Pose.from_list(action.detach().cpu())
        elif action_type == "delta_ee":
            target = self._robot_manager.get_ee_pose().add_bias(
                action[:3].detach().cpu().numpy(), coord="local"
            )
            target = target.add_rotation(
                action[3:6].detach().cpu().numpy(), coord="local"
            )
        else:
            raise ValueError(
                f"Unsupported action_type {action_type!r}; use qpos, ee, or delta_ee"
            )
        sequence = self._robot_manager.plan_arm(target)
        if sequence["status"] == "Fail":
            self.plan_success = False
            return self._get_observations()
        self.take_dense_action({"arm": sequence, "gripper": None}, is_save=False)
        self.take_action_cnt += 1
        return self._get_observations()

    def move(self, skill, tag="move", **kwargs):
        from .utils.motion import move

        return move(self, skill, tag=tag, **kwargs)

    def step_action(self, action):
        """Apply exactly one command, then sample the new observation."""
        if action.action != "tick":
            raise ValueError("move() must expand actions before step_action()")
        manager = self._robot_manager
        command = action.args
        allowed = {
            "arm",
            "arm_velocity",
            "gripper",
            "gripper_velocity",
            "opening_m",
            "phase",
        }
        if set(command) - allowed:
            raise ValueError(f"Unknown tick fields: {set(command)-allowed}")
        if "opening_m" in command:
            opening = command["opening_m"]
            if (
                not np.isfinite(opening)
                or not 0 <= opening <= 2 * manager.gripper_max_qpos
            ):
                raise ValueError("Opening must be finite and inside the gripper limits")
        if "arm" in command:
            command = dict(
                command,
                arm=torch.as_tensor(
                    command["arm"], device=self.device, dtype=torch.float32
                ),
            )
            if command["arm"].shape != (7,) or not torch.isfinite(command["arm"]).all():
                raise ValueError("Expected seven finite arm joint targets")
        if "gripper" in command:
            command = dict(
                command,
                gripper=torch.as_tensor(
                    command["gripper"], device=self.device, dtype=torch.float32
                ),
            )
            if not torch.isfinite(command["gripper"]).all():
                raise ValueError("Gripper joint targets must be finite")
        if "arm" in command:
            manager.set_arm(command["arm"], command.get("arm_velocity"))
        if "gripper" in command:
            manager.set_gripper(command["gripper"], command.get("gripper_velocity"))
        if "opening_m" in command:
            manager.set_gripper(command["opening_m"] / 2)
        return self.step()

    def step_check(self, observation):
        """True means this episode may continue; the runner invokes it each tick."""
        return True

    def final_check(self, observation):
        raise NotImplementedError("Each task defines its terminal state check")

    def take_dense_action(self, control_seq, is_save: bool = False):
        arm_seq = control_seq.get("arm")
        gripper_seq = control_seq.get("gripper")
        arm_steps = arm_seq["num_steps"] if arm_seq else 0
        gripper_steps = gripper_seq["num_steps"] if gripper_seq else 0
        for index in range(max(arm_steps, gripper_steps)):
            if arm_seq and index < arm_steps:
                self._robot_manager.set_arm(
                    arm_seq["position"][index], arm_seq.get("velocity", None)[index]
                )
            if gripper_seq and index < gripper_steps:
                self._robot_manager.set_gripper(
                    gripper_seq["position"][index],
                    gripper_seq.get("velocity", None)[index],
                )
            self.step()
        if arm_seq:
            self._robot_manager.set_arm(
                arm_seq["position"][-1], torch.zeros_like(arm_seq["position"][-1])
            )
        return True

    def delay(self, steps=20, **kwargs):
        from .utils.skill import wait

        return self.move(wait(self, int(steps)), tag=getattr(self, "phase", "wait"))

    def pre_move(self):
        return True

    def _play_once(self):
        return None

    def play_once(self):
        if self.pre_move() is False:
            return False
        return self._play_once()

    def _get_observations(self) -> dict[str, Any]:
        observations = {
            "embodiment": self._robot_manager.get_observations(),
            "actor": self._actor_manager.get_observations(),
            "step": self.step_count,
            "grasp_pose_wxyz": self._robot_manager.get_gripper_center_pose().tolist(),
            "gripper_opening_m": 2 * self._robot_manager.get_gripper_qpos(),
        }
        if self._xense_manager is not None:
            observations["sensors"] = {
                "xensews": self._xense_manager.get_observations()
            }
            observations["depth_mm"] = np.stack(
                [f["depth_mm"] for f in self._xense_manager.frames]
            )
            gels = self._xense_manager.last_gel_poses_xyzw
            observations["tactile_surface_pose_wxyz"] = gels[
                :, [0, 1, 2, 6, 3, 4, 5]
            ].tolist()
        return observations

    def _on_step(self) -> None:
        """Task hook after physics and before tactile observation sampling."""
        return None

    def _update_actor_visuals(self) -> None:
        if any(v.cfg.visualizer_type == "kit" for v in self.sim.visualizers):
            self._actor_manager.update_visuals()

    def create_noise(self, vec=(0.0, 0.0, 0.0), euler=(0.0, 0.0, 0.0)) -> Pose:
        return Pose.create_noise(vec, euler, rng=self.rng)

    def close(self) -> None:
        self._robot_manager.close()
        if self._xense_manager is not None:
            self._xense_manager.close()
        self.sim.stop()
