"""Physical rigid-gel grasp and sorting with optional Xense observations.

The destination still uses the known rough/plain label. This scripted task
validates manipulation and sensing, not a learned tactile classifier.
"""

from __future__ import annotations

import numpy as np
from isaaclab.assets import RigidObjectCfg
from isaaclab.utils import configclass
from ._base_task import BaseTask, BaseTaskCfg, BaseSceneCfg
from .actor.assets import usd_cfg
from .sensors.xense import XenseTactileCfg
from .utils import Pose


@configclass
class SceneCfg(BaseSceneCfg):
    green_pad: RigidObjectCfg = usd_cfg(
        "green_pad", "GreenPad.usd", (0.4, 0.08, 0.01), density=1000.0, collision=True
    )
    orange_pad: RigidObjectCfg = usd_cfg(
        "orange_pad",
        "OrangePad.usd",
        (0.4, -0.08, 0.01),
        density=1000.0,
        collision=True,
    )
    rough_prism: RigidObjectCfg = usd_cfg(
        "rough_prism",
        "RoughPrism.usd",
        (0.35, 1.0, 0.01),
        density=3_000.0,
        collision=True,
    )
    plain_prism: RigidObjectCfg = usd_cfg(
        "plain_prism",
        "PlainPrism.usd",
        (0.35, -1.0, 0.01),
        density=3_000.0,
        collision=True,
    )


@configclass
class TaskCfg(BaseTaskCfg):
    scene: SceneCfg = SceneCfg(num_envs=1, env_spacing=2.0, replicate_physics=True)
    choice: str | None = None
    release_after_place: bool = True
    xense: XenseTactileCfg | None = None
    execution_mode: str = "physical_contact"
    gripper_indent_m: float = 0.0005
    place_height_offset_m: float = -0.02
    release_gripper_steps: int = 60

    def __post_init__(self):
        if self.execution_mode != "physical_contact":
            raise ValueError("grasp_classify requires physical_contact execution")
        if self.choice not in (None, "rough", "plain"):
            raise ValueError("choice must be rough, plain, or None")
        from isaaclab_newton.physics import NewtonCfg, MJWarpSolverCfg

        if isinstance(self.sim.physics, NewtonCfg) and isinstance(
            self.sim.physics.solver_cfg, MJWarpSolverCfg
        ):
            self.sim.physics.solver_cfg.integrator = "implicitfast"
            self.sim.physics.solver_cfg.use_mujoco_contacts = False
            self.sim.physics.solver_cfg.nconmax = 1024
            self.sim.physics.solver_cfg.njmax = 4096
            self.sim.physics.num_substeps = max(4, self.sim.physics.num_substeps)
            self.sim.physics.default_shape_cfg.gap = 0.0001
        self.sim.physics_material.dynamic_friction = 1.0
        self.sim.physics_material.static_friction = 1.0
        self.robot.actual_ik_calibration = False
        # Native hand->finger 58.4 mm + authored gel center 54.4 mm.
        self.robot.gripper_offset = 0.1128


class Task(BaseTask):

    def _reset_actors(self):
        self.choice = self.cfg.choice or self.rng.choice(("rough", "plain"))
        actors = self._actor_manager.actors
        self.prism = actors[f"{self.choice}_prism"]
        self.target = actors["orange_pad" if self.choice == "rough" else "green_pad"]
        self.other_target = actors[
            "green_pad" if self.choice == "rough" else "orange_pad"
        ]
        self.prism.set_pose(Pose((0.4, 0.0, 0.001)))
        self._planning_exclude_actors = {self.prism.cfg.name}
        self.metadata.update(
            {
                "choice": self.choice,
                "target": self.target.cfg.name,
                "physical_dynamics": True,
                "classification": "known_label",
                "embodiment": "franka",
                "motion_backend": "curobo",
                "grasp_model": "rigid_contact",
                "attachment": False,
            }
        )
        self._grasp_lift_m = 0.0
        self._grasp_confirmed = False
        self._released = False
        if self._xense_manager is not None:
            self._xense_manager.set_target_actor(self.prism.cfg.name)

    def _move_ee(self, pose, phase):
        if not self.move(
            self.atom.move_to_pose(pose), tag=phase, time_dilation_factor=0.5
        ):
            return False
        for settle_steps in range(360):
            self.step()
            actual = self._robot_manager.get_ee_pose()
            position_error = float(np.linalg.norm(actual.p - pose.p))
            rotation_error = float(
                np.arccos(np.clip((np.trace(actual.R.T @ pose.R) - 1) / 2, -1, 1))
            )
            speed = float(
                self._robot_manager.robot.data.joint_vel.torch[
                    0, self._robot_manager._arm_ids
                ]
                .abs()
                .max()
            )
            if position_error < 0.002 and rotation_error < 0.02 and speed < 0.01:
                break
        self.metadata.setdefault("tracking", []).append(
            {
                "phase": phase,
                "target": pose.tolist(),
                "actual": actual.tolist(),
                "position_error_m": position_error,
                "rotation_error_rad": rotation_error,
                "settle_steps": settle_steps + 1,
                "qpos": self._robot_manager.get_qpos()[0].cpu().tolist(),
                "qtarget": self._robot_manager.robot.data.joint_pos_target.torch[0]
                .cpu()
                .tolist(),
            }
        )
        if position_error > 0.005 or rotation_error > 0.05:
            self.metadata["grasp_failure"] = (
                f"{phase}: end-effector did not reach target"
            )
            return False
        return True

    def pre_move(self):
        self.delay(120, force=True)
        self._initial_prism_pose = self.prism.get_pose()
        vertices, _ = self.prism.sensor_mesh()
        lower, upper = vertices.min(0), vertices.max(0)
        center = (lower + upper) / 2
        # Grip the upper section so the native palm capsule clears the top
        # of this 90 mm prism. A mid-height grasp puts the palm into its top.
        center[2] = lower[2] + 0.7 * (upper[2] - lower[2])
        contact = self._initial_prism_pose.add_bias(center, coord="local")
        grasp = Pose(contact.p, (0.0, 1.0, 0.0, 0.0))
        ee = self._robot_manager.gripper_center_to_ee(grasp)
        self.metadata["grasp_contact_pose"] = grasp.tolist()
        # Each gel surface is 0.486 mm inboard of its finger origin. Close
        # by the configured indentation past contact, with a bounded drive force.
        width = float(vertices[:, 1].max() - vertices[:, 1].min())
        close_percent = (
            width / 2 + 0.000486 - self.cfg.gripper_indent_m
        ) / self._robot_manager.gripper_max_qpos
        self.metadata["gripper_command_sequence"] = [
            {"phase": "open", "percent": 1.0},
            {"phase": "close", "percent": close_percent},
        ]
        if not self.move(self.atom.open_gripper(1.0), tag="open"):
            return False
        self.delay(60, force=True)
        if not self._move_ee(ee.add_bias((0, 0, 0.08), coord="world"), "pregrasp"):
            return False
        if not self._move_ee(ee, "approach"):
            return False
        if not self.move(
            self.atom.close_gripper(close_percent, gripper_steps=240), tag="close"
        ):
            return False
        self.delay(120, force=True)
        self.metadata["closed_object_pose"] = self.prism.get_pose().tolist()
        self.metadata["closed_gripper_qpos"] = (
            self._robot_manager.get_qpos()[0, self._robot_manager._gripper_ids]
            .cpu()
            .tolist()
        )
        if self._xense_manager is not None:
            self.metadata["closed_force_norm"] = self._xense_manager.get_observations()[
                "force_norm"
            ].tolist()
            self.metadata["closed_depth_max_mm"] = [
                float(f["depth_mm"].max()) for f in self._xense_manager.frames
            ]
        if not self._move_ee(ee.add_bias((0, 0, 0.10), coord="world"), "lift"):
            return False
        self._grasp_lift_m = float(
            self.prism.get_pose().p[2] - self._initial_prism_pose.p[2]
        )
        self._grasp_confirmed = self._grasp_lift_m > 0.05
        self.metadata.update(
            {
                "lift_height_m": self._grasp_lift_m,
                "lift_object_pose": self.prism.get_pose().tolist(),
                "grasp_confirmed_by_dynamics": self._grasp_confirmed,
            }
        )
        if not self._grasp_confirmed:
            self.metadata["grasp_failure"] = "prism did not lift with the rigid gels"
            return False
        pad_vertices, _ = self.target.sensor_mesh()
        # Actor origins are at the prism base and pad base, not their centers.
        height = (
            float(pad_vertices[:, 2].max() - vertices[:, 2].min())
            + self.cfg.place_height_offset_m
        )
        self.target_pose = self.target.get_pose().add_bias(
            (0, 0, height), coord="local"
        )
        return True

    def _play_once(self):
        if not self._grasp_confirmed:
            return False
        above = self.target_pose.add_bias((0, 0, 0.06), coord="world")
        if not self._move_ee(
            self.atom.get_place_pose(self.prism, above, pre_dis=0), "transfer"
        ):
            return False
        if not self._move_ee(
            self.atom.get_place_pose(self.prism, self.target_pose, pre_dis=0), "lower"
        ):
            return False
        if self.cfg.release_after_place:
            if not self.move(
                self.atom.open_gripper(
                    1.0, gripper_steps=self.cfg.release_gripper_steps
                ),
                tag="release",
            ):
                return False
            self.delay(60, force=True)
            self._released = True
            retreat = self._robot_manager.get_ee_pose().add_bias(
                (0, 0, 0.08), coord="world"
            )
            if not self._move_ee(retreat, "retreat"):
                return False
        self._planning_exclude_actors = set()
        self.delay(120, force=True)
        relative = self.prism.get_pose().rebase(self.target_pose)
        self.metadata.update(
            {
                "place_error_m": float(np.linalg.norm(relative.p)),
                "final_object_pose": self.prism.get_pose().tolist(),
                "target_pose": self.target_pose.tolist(),
                "released": self._released,
                "final_up_alignment": float(relative.R[2, 2]),
            }
        )
        self.eval_success = self.final_check()
        return self.eval_success

    def final_check(self, observation=None):
        if (
            not hasattr(self, "target_pose")
            or not self._grasp_confirmed
            or not self._released
        ):
            return False
        relative = self.prism.get_pose().rebase(self.target_pose)
        return bool(
            np.all(np.abs(relative.p) < np.array([0.02, 0.02, 0.01]))
            and relative.R[2, 2] > 0.965
        )
