"""Franka robot manager migrated from UniVTAC's rigid-body control path."""

from __future__ import annotations

from typing import TYPE_CHECKING
import math
import socket

import torch
from isaaclab.assets import Articulation

from ..utils.transforms import Pose
from .robot_cfg import RobotCfg
from .curobo_planner import CuroboPlanner, CuroboPlannerCfg
from .curobo_client import CuroboWebsocketClient
from .curobo_service import CuroboServiceProcess
from .trajectory import motor_target_bridge, quintic_positions
from ..utils.paths import ASSETS_ROOT

if TYPE_CHECKING:
    from .._base_task import BaseTask


class RobotManager:
    arm_id = "franka"
    pad_ids = ("franka/left_pad", "franka/right_pad")

    # Franka limits used by both CuRobo and the Newton articulation.  Keeping
    # the calibrated trajectory inside the same limits avoids a transient
    # contact impulse pushing the planner's next start state outside its
    # admissible range.
    _ARM_LOWER = (-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973)
    _ARM_UPPER = (2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973)
    def __init__(self, robot_cfg: RobotCfg, task: "BaseTask", robot: Articulation | None = None):
        if robot_cfg.robot is None:
            raise ValueError("RobotCfg.robot must be configured")
        self.cfg = robot_cfg
        self.task = task
        self.device = task.device
        self.robot = robot if robot is not None else Articulation(robot_cfg.robot)
        task.scene.articulations["robot"] = self.robot
        self.hand_name = "panda_hand"
        self._arm_joint_names = [f"panda_joint{i}" for i in range(1, 8)]
        self._gripper_joint_names = ["panda_finger_joint1", "panda_finger_joint2"]
        self.gripper_max_qpos = robot_cfg.gripper_max_qpos
        self.origin_pose = Pose()
        self.planner: CuroboPlanner | CuroboWebsocketClient | None = None
        self._online_ik_target: Pose | None = None
        self._curobo_service = None
        # Websocket CuRobo is a separate process/environment.  Keep its port
        # and service lifetime inside the robot manager, rather than making
        # each task start a planner as part of its action code.  A local
        # planner is intentionally deferred until setup() has populated the
        # articulation state and root pose.
        # Planner joint names/root pose become available only after sim.reset.

    def setup(self) -> None:
        body_ids, _ = self.robot.find_bodies(self.hand_name)
        if not body_ids:
            raise RuntimeError(f"Unable to find robot end-effector body {self.hand_name!r}")
        self._body_idx = body_ids[0]
        self._jacobian_body_idx = self._body_idx - int(self.robot.is_fixed_base)
        self.joint_name_to_id = {name: i for i, name in enumerate(self.robot.joint_names)}
        self._arm_ids = torch.tensor([self.joint_name_to_id[n] for n in self._arm_joint_names], device=self.device)
        self._gripper_ids = torch.tensor([self.joint_name_to_id[n] for n in self._gripper_joint_names], device=self.device)
        # Franka exposes a single actuated finger.  The second prismatic DOF
        # is a Newton mimic follower authored in the composed USD asset; do
        # not send it an independent position target, otherwise the passive
        # DOF can fight the mimic/contact constraint.
        self._gripper_command_ids = self._gripper_ids[:1]
        self._all_ids = torch.cat((self._arm_ids, self._gripper_ids))
        self.origin_pose = self.get_ee_pose()

    def _ensure_planner(self) -> CuroboPlanner | CuroboWebsocketClient:
        if not self.cfg.curobo_enabled:
            raise RuntimeError("CuRobo planning is disabled in RobotCfg.curobo_enabled")
        if self.planner is None:
            yaml_path = self.cfg.curobo_yaml or str(ASSETS_ROOT / "embodiments" / "franka" / "curobo.yml")
            if self.cfg.curobo_backend == "websocket":
                # Articulation buffers are initialized by BaseTask.reset.
                self._initialize_websocket_planner(yaml_path)
            elif self.cfg.curobo_backend == "local":
                self.planner = CuroboPlanner(
                    self.task,
                    CuroboPlannerCfg(
                        dt=self.task.cfg.sim.dt,
                        yaml_path=yaml_path,
                        all_joints_name=list(self.robot.joint_names),
                        active_joints_name=list(self._arm_joint_names),
                        time_dilation_factor=self.cfg.curobo_time_dilation_factor,
                    ),
                    self.get_root_pose(),
                )
            else:
                raise ValueError(f"Unsupported RobotCfg.curobo_backend={self.cfg.curobo_backend!r}")
        return self.planner

    def _initialize_websocket_planner(self, yaml_path: str | None = None) -> None:
        """Start/connect the configured CuRobo websocket endpoint eagerly."""
        if self.planner is not None:
            return
        yaml_path = yaml_path or self.cfg.curobo_yaml or str(
            ASSETS_ROOT / "embodiments" / "franka" / "curobo.yml"
        )
        if self.cfg.curobo_server_url is None:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                sock.bind(("127.0.0.1", 0))
                port = int(sock.getsockname()[1])
            self.cfg.curobo_server_url = f"ws://127.0.0.1:{port}"
        if self.cfg.curobo_autostart:
            self._curobo_service = CuroboServiceProcess(
                self.cfg.curobo_server_url,
                yaml_path,
                self.task.cfg.sim.dt,
                timeout=self.cfg.curobo_startup_timeout,
            )
            self._curobo_service.ensure_started()
        self.planner = CuroboWebsocketClient(
            self.task,
            self.cfg.curobo_server_url,
            self.cfg.curobo_timeout,
            all_joint_names=list(self.robot.joint_names),
            active_joint_names=list(self._arm_joint_names),
            dt=self.task.cfg.sim.dt,
            time_dilation_factor=self.cfg.curobo_time_dilation_factor,
        )

    def close(self):
        if self._curobo_service is not None:
            self._curobo_service.close()
            self._curobo_service = None
        self.planner = None

    def get_ee_pose(self) -> Pose:
        ee_pos = self.robot.data.body_link_pos_w.torch[:, self._body_idx]
        # Isaac Lab stores quaternions as xyzw; Pose and CuRobo use wxyz.
        ee_quat = self.robot.data.body_link_quat_w.torch[:, self._body_idx][0]
        quat_wxyz = torch.cat((ee_quat[3:], ee_quat[:3]))
        return Pose.from_list(torch.cat((ee_pos[0], quat_wxyz)).detach().cpu())

    def get_gripper_center_pose(self) -> Pose:
        return self.get_ee_pose().add_bias((0.0, 0.0, self.cfg.gripper_offset), coord="local")

    def get_root_pose(self) -> Pose:
        raw = self.robot.data.root_pose_w.torch[0].detach().cpu()
        return Pose.from_list(torch.cat((raw[:3], raw[6:7], raw[3:6])))

    def get_curobo_base_pose(self) -> Pose:
        return self.get_root_pose().add_offset(Pose.from_list(self.cfg.curobo_base_offset), coord="local")

    def gripper_center_to_ee(self, pose: Pose) -> Pose:
        return pose.add_bias((0.0, 0.0, -self.cfg.gripper_offset), coord="local")

    def ee_to_gripper_center(self, pose: Pose) -> Pose:
        return pose.add_bias((0.0, 0.0, self.cfg.gripper_offset), coord="local")

    def get_grasp_perfect_direction(self):
        return "top_down"

    def get_inhand_pose(self, actor):
        return actor.get_pose().rebase(self.get_gripper_center_pose())

    def get_qpos(self) -> torch.Tensor:
        return self.robot.data.joint_pos.torch.clone()

    def get_gripper_qpos(self) -> float:
        return float(self.get_qpos()[0, self._gripper_ids[0]].item())

    def gripper_percent2qpos(self, percentage: float) -> float:
        return float(max(0.0, min(1.0, percentage)) * self.gripper_max_qpos)

    def set_arm(self, position: torch.Tensor, velocity: torch.Tensor | None = None) -> None:
        position = position.to(device=self.device, dtype=torch.float32)
        if position.ndim == 1:
            position = position.unsqueeze(0)
        if self._online_ik_target is not None:
            # Closed-loop task-space correction for composed/native assets.
            # The target is converted to a small joint-position increment at
            # every physics step, while Newton still applies the configured
            # joint drive and all contacts remain physical.
            target_p = torch.as_tensor(self._online_ik_target.p, dtype=torch.float32, device=self.device)
            pose = self.get_ee_pose()
            cur_p = torch.as_tensor(pose.p, dtype=torch.float32, device=self.device)
            err = target_p - cur_p
            # Isaac Lab Jacobians use linear then angular rows and omit the
            # fixed root from their body axis.
            jac = self.robot.data.body_link_jacobian_w.torch[0, self._jacobian_body_idx, :3, self._arm_ids]
            dq = jac.T @ torch.linalg.solve(jac @ jac.T + 3e-3 * torch.eye(3, device=self.device), err)
            dq = torch.clamp(dq, -0.02, 0.02)
            measured = self.get_qpos()[0][:7]
            position = (measured + dq).unsqueeze(0)
        lower = torch.as_tensor(self._ARM_LOWER, device=self.device, dtype=position.dtype)
        upper = torch.as_tensor(self._ARM_UPPER, device=self.device, dtype=position.dtype)
        position = torch.clamp(position, lower, upper)
        self._last_arm_position_target = position.detach().clone()
        self.robot.set_joint_position_target(position, joint_ids=self._arm_ids)
        # The Newton MuJoCo Franka uses the authored position drive.  Sending
        # CuRobo's feed-forward velocity as a second target makes the velocity
        # drive fight that position controller and causes large endpoint drift.
        # Keep the optional velocity in the planner result for callers, but let
        # the backend's position drive track the dense trajectory.

    def set_gripper(self, position: torch.Tensor | float, velocity: torch.Tensor | None = None) -> None:
        if not isinstance(position, torch.Tensor):
            position = torch.tensor([position, position], device=self.device, dtype=torch.float32)
        position = position.reshape(-1)
        if position.numel() == 0:
            raise ValueError("Gripper target cannot be empty")
        if position.numel() == 1:
            position = position.repeat(2)
        elif position.numel() > 2:
            position = position[:2]
        position = position.to(device=self.device, dtype=torch.float32)
        # Newton can briefly overshoot a prismatic target during contact.  Do
        # not feed a negative command back into the leader drive; the passive
        # follower is constrained by NewtonMimicAPI.
        position = torch.clamp(position, 0.0, self.gripper_max_qpos).unsqueeze(0)
        self.robot.set_joint_position_target(position[:, :1], joint_ids=self._gripper_command_ids)

    def set_qpos(self, qpos: torch.Tensor) -> None:
        qpos = qpos.to(device=self.device, dtype=torch.float32).reshape(-1)
        if qpos.numel() not in (8, 9):
            raise ValueError(f"Expected 8 (7 arm + 1 gripper) or 9 joint values, got {qpos.numel()}")
        self.set_arm(qpos[:7])
        self.set_gripper(qpos[7:])

    def get_observations(self) -> dict[str, torch.Tensor]:
        return {"joint": self.get_qpos()[0], "ee": self.get_ee_pose().totensor(device=self.device)}

    def plan_arm(self, target_pose: Pose, constraint_pose=None, pre_dis=None, time_dilation_factor=None):
        """Plan an arm trajectory and return the legacy UniVTAC sequence dict."""
        planner = self._ensure_planner()
        current = self.get_qpos()[0]
        lower = torch.as_tensor(self._ARM_LOWER, device=self.device, dtype=current.dtype)
        upper = torch.as_tensor(self._ARM_UPPER, device=self.device, dtype=current.dtype)
        # Use a small interior margin because CuRobo rejects a start exactly
        # on a limit after a hard Newton contact.
        margin = 2e-3
        current = current.clone()
        current[:7] = torch.clamp(current[:7], lower + margin, upper - margin)
        velocity = self.robot.data.joint_vel.torch[0]
        if getattr(self.task.cfg, "record_diagnostics", False):
            self.task.metadata.setdefault("planning_requests", []).append(dict(
                target_pose_wxyz=target_pose.tolist(), base_pose_wxyz=self.get_curobo_base_pose().tolist(),
                start_q=current[:7].detach().cpu().tolist(), phase=getattr(self.task, "phase", "")))
        result = planner.plan_path(
            current,
            velocity,
            target_pose,
            pre_dis=pre_dis,
            constraint_pose=constraint_pose,
            time_dilation_factor=time_dilation_factor,
        )
        success = bool(result.success.item() if hasattr(result.success, "item") else result.success)
        # CuRobo's standard Panda URDF cannot solve the very low calibrated
        # Xense finger plane, while the composed Newton asset can.  Validate
        # the same approach with a reachable proxy 12 cm higher, then let the
        # simulator-side IK below compute the real hand-frame goal.
        if not success and self.cfg.actual_ik_calibration:
            proxy = target_pose.add_bias((0.0, 0.0, 0.12), coord="world")
            result = planner.plan_path(
                current,
                velocity,
                proxy,
                pre_dis=pre_dis,
                constraint_pose=constraint_pose,
                time_dilation_factor=time_dilation_factor,
            )
            success = bool(result.success.item() if hasattr(result.success, "item") else result.success)
        if not success or result.interpolated_plan is None:
            return {"status": "Fail", "num_steps": 0, "planner_status": getattr(result, "status", None)}
        position = result.interpolated_plan.position
        plan_velocity = result.interpolated_plan.velocity
        if position.ndim == 3:
            position = position[0]
        if plan_velocity is None:
            plan_velocity = torch.zeros_like(position)
        elif plan_velocity.ndim == 3:
            plan_velocity = plan_velocity[0]
        result_dict = {
            "status": "Success",
            "backend": planner.backend,
            "num_steps": int(position.shape[0]),
            "position": position,
            "velocity": plan_velocity,
        }
        if self.cfg.curobo_transition_time_s > 0 and not self.cfg.actual_ik_calibration:
            motor_target = self.robot.data.joint_pos_target.torch[0, self._arm_ids].clone()
            bridge, bridge_velocity = motor_target_bridge(
                motor_target, position[0], self.task.cfg.sim.dt, self.cfg.curobo_transition_time_s
            )
            result_dict.update(
                position=torch.cat((bridge[:-1], position)),
                velocity=torch.cat((bridge_velocity[:-1], plan_velocity)),
                num_steps=len(bridge)-1+len(position),
                transition=dict(bridge_steps=len(bridge)-1,
                                motor_target_delta_rad=float((motor_target-position[0]).abs().max())),
            )
        if self.cfg.actual_ik_calibration:
            # CuRobo validates the proxy path, then the actual composed hand
            # target is tracked online from measured Newton state.  Reusing a
            # precomputed q trajectory is unsafe under the extra payload.
            self._online_ik_target = target_pose
            steps = max(180, int(240 * min(3.0, float(position.shape[0]) / 120.0)))
            result_dict = {
                "status": "Success",
                "backend": f"{result_dict.get('backend', 'curobo')}+online_ik",
                "num_steps": steps,
                "position": current[:7].unsqueeze(0).repeat(steps, 1),
                "velocity": torch.zeros((steps, 7), device=self.device),
            }
        if getattr(self.task.cfg, "record_diagnostics", False):
            self.task.metadata.setdefault("planned_endpoints", []).append(dict(
                phase=getattr(self.task, "phase", ""), target_pose_wxyz=target_pose.tolist(),
                planned_final_q=result_dict["position"][-1].detach().cpu().tolist(),
                steps=result_dict["num_steps"], backend=result_dict["backend"],
            ))
        return result_dict

    @staticmethod
    def _quat_error_wxyz(current, target):
        """Return a small-angle rotation vector taking current to target."""
        cw, cx, cy, cz = [float(v) for v in current]
        tw, tx, ty, tz = [float(v) for v in target]
        # target * inverse(current)
        return torch.tensor((
            tw * (-cx) + tx * cw + ty * (-cz) - tz * (-cy),
            tw * (-cy) - tx * (-cz) + ty * cw + tz * (-cx),
            tw * (-cz) + tx * (-cy) - ty * (-cx) + tz * cw,
        ), dtype=torch.float32) * 2.0

    def _calibrate_composed_hand_trajectory(self, target_pose: Pose, current: torch.Tensor, planned: dict):
        """Reconcile the XenseWS USD hand frame with the CuRobo URDF.

        CuRobo still performs collision-aware planning and validates the target.
        The flattened TacEx arm, however, uses rotated joint frames, so its
        URDF trajectory can miss the real hand by several centimeters.  A
        short simulator-side Jacobian solve computes the equivalent joint goal;
        the returned trajectory is then position-driven and physically
        executed by Newton.  The temporary IK writes are restored before the
        trajectory starts, so the task never teleports the object or creates a
        kinematic attachment.
        """
        saved_q = self.get_qpos()[0].detach().clone()
        saved_v = self.robot.data.joint_vel.torch[0].detach().clone()
        work = saved_q.clone()
        target_p = torch.as_tensor(target_pose.p, dtype=torch.float32, device=self.device)
        target_q = torch.as_tensor(target_pose.q, dtype=torch.float32, device=self.device)
        try:
            lower = torch.as_tensor(self._ARM_LOWER, device=self.device, dtype=work.dtype)
            upper = torch.as_tensor(self._ARM_UPPER, device=self.device, dtype=work.dtype)
            for _ in range(45):
                pose = self.get_ee_pose()
                cur_p = torch.as_tensor(pose.p, dtype=torch.float32, device=self.device)
                cur_q = torch.as_tensor(pose.q, dtype=torch.float32, device=self.device)
                err = torch.cat((target_p - cur_p, self._quat_error_wxyz(cur_q, target_q).to(self.device)))
                if float(torch.linalg.vector_norm(err[:3])) < 5e-4:
                    break
                jac = self.robot.data.body_link_jacobian_w.torch[0, self._jacobian_body_idx, :, self._arm_ids]
                damped = jac.T @ torch.linalg.solve(jac @ jac.T + 1e-4 * torch.eye(6, device=self.device), err)
                damped = torch.clamp(damped, -0.12, 0.12)
                work[:7] = torch.clamp(work[:7] + damped, lower, upper)
                self.robot.write_joint_position_to_sim_index(position=work.unsqueeze(0))
                self.robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(work).unsqueeze(0))
                # Keep the authored position drive aligned with the temporary
                # IK state.  Writing qpos alone is immediately overwritten by
                # the previous planner target on the next Newton step.
                self.set_arm(work[:7])
                self.task.scene.write_data_to_sim()
                self.task.sim.step(render=False)
                self.task.scene.update(self.task.cfg.sim.dt)
            goal = torch.clamp(self.get_qpos()[0][:7].detach().clone(), lower + 1e-3, upper - 1e-3)
        finally:
            self.robot.write_joint_position_to_sim_index(position=saved_q.unsqueeze(0))
            self.robot.write_joint_velocity_to_sim_index(velocity=saved_v.unsqueeze(0))
            self.set_arm(saved_q[:7])
            self.task.scene.write_data_to_sim()
            self.task.sim.step(render=False)
            self.task.scene.update(self.task.cfg.sim.dt)
        start = current[:7].detach().clone()
        distance = float(torch.linalg.vector_norm(goal - start).item())
        # Dense position targets let the high-PD Newton drive follow the
        # calibrated path without compressing the contact approach.
        steps = max(180, int(240 * min(3.0, distance + 0.5)))
        positions = torch.linspace(0.0, 1.0, steps, device=self.device).unsqueeze(1)
        positions = start.unsqueeze(0) + positions * (goal - start).unsqueeze(0)
        return {
            "status": "Success",
            "backend": f"{planned.get('backend', 'curobo')}+actual_ik",
            "num_steps": int(steps),
            "position": positions,
            "velocity": torch.zeros_like(positions),
            "calibration_goal": goal.detach().cpu().tolist(),
            "calibration_pose": self.get_ee_pose().tolist(),
        }

    def plan_gripper(self, target, type="percent", steps: int = 20):
        target = self.gripper_percent2qpos(float(target)) if type == "percent" else float(target)
        if self.cfg.smooth_gripper_motion:
            # Start from the held motor target, preserving contact preload.
            start = self.robot.data.joint_pos_target.torch[0, self._gripper_ids[:1]].clone()
            goal = torch.full_like(start, target)
            # The quintic's peak scale derivative is 1.875: lengthen duration
            # so peak closing speed does not exceed the former linear profile.
            count = max(2, math.ceil(max(1, steps-1) * 1.875) + 1)
            position, velocity = quintic_positions(start, goal, count, self.task.cfg.sim.dt)
            return dict(status="success", num_steps=count, position=position.repeat(1,2),
                        velocity=velocity.repeat(1,2), profile="quintic")
        start = self.get_gripper_qpos()
        position = torch.linspace(start, target, max(1, steps), device=self.device).unsqueeze(1).repeat(1, 2)
        velocity = torch.zeros_like(position)
        return {"status": "success", "num_steps": position.shape[0], "position": position, "velocity": velocity}

    def plan_measured_position_correction(self, target_position, steps: int = 240, max_joint_step_rad: float = .005, preserve_drive_bias: bool = False):
        """Build a physical joint trajectory for a small measured Cartesian correction.

        This is deliberately a position-only Newton correction.  It does not
        write joint state or attach an object; the authored articulation drive
        executes the returned joint targets and contacts remain solver-owned.
        It is used after CuRobo reaches its valid approach pose, because the
        stock CuRobo Panda model does not accept the low finger-plane target.
        """
        target = torch.as_tensor(target_position, device=self.device, dtype=torch.float32).reshape(3)
        start = self.get_qpos()[0][:7].detach().clone()
        current = torch.as_tensor(self.get_ee_pose().p, device=self.device, dtype=torch.float32)
        error = target - current
        jac = self.robot.data.body_link_jacobian_w.torch[0, self._jacobian_body_idx, :3, self._arm_ids]
        damping = 2e-3 * torch.eye(3, device=self.device)
        dq = jac.T @ torch.linalg.solve(jac @ jac.T + damping, error)
        dq = torch.clamp(dq, -max_joint_step_rad, max_joint_step_rad)
        lower = torch.as_tensor(self._ARM_LOWER, device=self.device, dtype=start.dtype)
        upper = torch.as_tensor(self._ARM_UPPER, device=self.device, dtype=start.dtype)
        if preserve_drive_bias:
            # Keep the held drive preload (gravity/contact bias), while using
            # the current measured Cartesian error for the same fixed goal.
            # Starting each retry from measured q would discard that preload.
            held = getattr(self, '_last_arm_position_target', None)
            if held is not None:
                start = held[0].detach().clone()
        goal = torch.clamp(start + dq, lower, upper)
        n = max(1, int(steps))
        alpha = torch.linspace(0.0, 1.0, n, device=self.device).unsqueeze(1)
        position = start.unsqueeze(0) + alpha * (goal - start).unsqueeze(0)
        return {
            "status": "Success",
            "backend": "newton_measured_position_correction",
            "num_steps": n,
            "position": position,
            "velocity": torch.zeros_like(position),
            "target_position": target.detach().cpu().tolist(),
            "joint_goal": goal.detach().cpu().tolist(),
        }
