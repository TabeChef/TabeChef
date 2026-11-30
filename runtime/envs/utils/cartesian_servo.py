"""Continuous Cartesian velocity tracking through bounded joint drive targets.

This is a position-drive servo, not a force/torque impedance controller.
Newton owns joint dynamics and contact response throughout.
"""

import numpy as np
import torch


def norm_limited_vector(vector,limit):
    """Bound magnitude without changing a Cartesian path direction."""
    value=np.asarray(vector,dtype=float)
    return value*min(1.,float(limit)/max(float(np.linalg.norm(value)),1.e-15))


class CartesianServo:
    def __init__(
        self, robot, dt, *, velocity_limit=0.15, acceleration_limit=0.5, jerk_limit=5.0
    ):
        self.robot = robot
        self.dt = float(dt)
        self.velocity_limit = velocity_limit
        self.acceleration_limit = acceleration_limit
        self.jerk_limit = jerk_limit
        # Preserve the existing motor preload rather than restarting at measured q.
        self.position = robot.robot.data.joint_pos_target.torch[
            0, robot._arm_ids
        ].clone()
        self.velocity = torch.zeros_like(self.position)
        self.acceleration = torch.zeros_like(self.position)
        self.peak_velocity = 0.0
        self.peak_acceleration = 0.0
        self.peak_jerk = 0.0

    def target(self, twist):
        twist = torch.as_tensor(
            twist, device=self.position.device, dtype=self.position.dtype
        )
        if twist.shape != (6,) or not torch.isfinite(twist).all():
            raise ValueError("Cartesian servo requires a finite six-dimensional twist")
        robot = self.robot
        jac = robot.robot.data.body_link_jacobian_w.torch[
            0, robot._jacobian_body_idx, :, robot._arm_ids
        ]
        desired = jac.T @ torch.linalg.solve(
            jac @ jac.T + 0.0004 * torch.eye(6, device=jac.device), twist
        )
        measured = robot.robot.data.joint_pos.torch[0, robot._arm_ids]
        # Slow further loading when a joint drive is already far ahead of the body.
        lead = self.position - measured
        desired -= 2.0 * torch.sign(lead) * torch.clamp(lead.abs() - 0.04, min=0)
        desired = torch.clamp(desired, -self.velocity_limit, self.velocity_limit)
        wanted_acceleration = torch.clamp(
            (desired - self.velocity) / 0.08,
            -self.acceleration_limit,
            self.acceleration_limit,
        )
        previous = self.acceleration.clone()
        self.acceleration += torch.clamp(
            wanted_acceleration - self.acceleration,
            -self.jerk_limit * self.dt,
            self.jerk_limit * self.dt,
        )
        self.velocity += self.acceleration * self.dt
        self.position += self.velocity * self.dt
        lower = torch.as_tensor(robot._ARM_LOWER, device=jac.device)
        upper = torch.as_tensor(robot._ARM_UPPER, device=jac.device)
        if (
            not torch.isfinite(self.position).all()
            or torch.any(self.position <= lower)
            or torch.any(self.position >= upper)
        ):
            raise RuntimeError("Cartesian servo reached a joint position limit")
        self.peak_velocity = max(self.peak_velocity, float(self.velocity.abs().max()))
        self.peak_acceleration = max(
            self.peak_acceleration, float(self.acceleration.abs().max())
        )
        self.peak_jerk = max(
            self.peak_jerk,
            float(((self.acceleration - previous) / self.dt).abs().max()),
        )
        return self.position.clone()

    def command(self, twist):
        self.robot.set_arm(self.target(twist))

    def diagnostics(self):
        return dict(
            controller="continuous_cartesian_position_drive",
            peak_target_velocity_rad_s=self.peak_velocity,
            peak_target_acceleration_rad_s2=self.peak_acceleration,
            peak_target_jerk_rad_s3=self.peak_jerk,
        )


def hold_twist(pose, anchor, *, linear_limit=0.002):
    from scipy.spatial.transform import Rotation

    twist = np.zeros(6)
    twist[:3] = np.clip(2 * (anchor.p - pose.p), -linear_limit, linear_limit)
    twist[3:] = np.clip(
        2 * Rotation.from_matrix(anchor.R @ pose.R.T).as_rotvec(), -0.04, 0.04
    )
    return twist
