"""Simulator-free skill protocol used by main-style task modules.

The physical lifecycle remains in ``BaseTask`` and each task's ``Task`` class.
This module owns only result, contact, safety, hold, and expert-action helpers;
it never creates a simulator or resets a scene.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, field
import math
from typing import Mapping
import numpy as np


@dataclass(frozen=True)
class GoalStatus:
    reached: bool
    checks: dict[str, bool]
    failures: tuple[str, ...] = ()

    @property
    def eligible(self):
        return self.reached and all(self.checks.values()) and not self.failures


def threshold_goal(
    metrics: Mapping,
    *,
    height: tuple[str, float],
    limits: Mapping[str, tuple[float, str]] | None = None,
    strict_height: bool = False,
) -> GoalStatus:
    """Check actual object measurements; a missing/nonfinite value fails closed.

    Height not yet reached is normal during approach. Constraint violations are
    episode failures and are latched by the environment, including before hold.
    """
    limits = limits or {}
    height_key, target = height
    values = {key: metrics.get(key) for key in (height_key, *limits)}
    if any(
        value is None or not math.isfinite(float(value)) for value in values.values()
    ):
        return GoalStatus(
            False, {key: False for key in values}, ("invalid_goal_metrics",)
        )
    checks = {
        key: float(values[key]) <= maximum for key, (maximum, _) in limits.items()
    }
    failures = tuple(reason for key, (_, reason) in limits.items() if not checks[key])
    reached = (
        values[height_key] > target if strict_height else values[height_key] >= target
    )
    return GoalStatus(bool(reached), checks, failures)


@dataclass
class HoldProgress:
    """Count every outer step; success requires a currently sustained hold."""

    dt: float
    hold_s: float
    hold_steps: int = field(default=0, init=False)
    first_completion_step: int | None = field(default=None, init=False)
    last_step: int = field(default=0, init=False)

    def __post_init__(self):
        if not all(math.isfinite(x) and x > 0 for x in (self.dt, self.hold_s)):
            raise ValueError("dt and hold_s must be positive and finite")

    @property
    def required_steps(self):
        return math.ceil(self.hold_s / self.dt)

    @property
    def success(self):
        return self.hold_steps >= self.required_steps

    def update(self, step: int, eligible: bool):
        if step != self.last_step + 1:
            raise ValueError("Hold progress requires every consecutive outer step")
        self.last_step = step
        self.hold_steps = self.hold_steps + 1 if eligible else 0
        if self.success and self.first_completion_step is None:
            self.first_completion_step = step


@dataclass(frozen=True)
class SafetyConfig:
    signal: str = "depth"
    normal_force_per_pad_n: float = 1.0
    max_depth_mm: float | None = 0.8
    unsafe_consecutive_steps: int = 50
    contact_on_mm: float = 0.015
    contact_off_mm: float = 0.002
    contact_establish_steps: int = 5
    calibration: str = "engineering_prior_not_measured"
    force_source: str = "uncalibrated_sdk_sum_absolute_local_normal_node_forces"

    def __post_init__(self):
        if self.signal not in ("force", "depth"):
            raise ValueError("Unknown safety signal")
        if not all(
            math.isfinite(x) and x > 0
            for x in (
                self.normal_force_per_pad_n,
                self.contact_on_mm,
                self.contact_off_mm,
                self.unsafe_consecutive_steps,
                self.contact_establish_steps,
            )
        ):
            raise ValueError("Thresholds and step windows must be positive and finite")
        if self.max_depth_mm is not None and (
            not math.isfinite(self.max_depth_mm) or self.max_depth_mm <= 0
        ):
            raise ValueError("Depth limit must be positive and finite when configured")
        if self.contact_off_mm >= self.contact_on_mm:
            raise ValueError("Contact hysteresis requires off < on")
        if any(
            type(x) is not int
            for x in (self.unsafe_consecutive_steps, self.contact_establish_steps)
        ):
            raise ValueError("Step windows must be integers")


@dataclass
class CollectionMonitor:
    """Update exactly once per outer simulation step, never once per saved frame."""

    config: SafetyConfig
    unsafe_runs: list = field(default_factory=lambda: [0, 0])
    max_unsafe_runs: list = field(default_factory=lambda: [0, 0])
    unsafe_episode: bool = False
    unsafe_event_count: int = 0
    contact_streak: int = 0
    contact_established_step: int | None = None
    first_contact_loss_step: int | None = None
    contact_loss_steps: int = 0
    tracked_contact_steps: int = 0
    bilateral_contact_steps: int = 0
    last_step: int = 0
    invalid_sensor_data: bool = False
    contact_active: list = field(default_factory=lambda: [False, False])
    events: list = field(default_factory=list)

    def update(self, step, depths_mm, normal_forces_n, *, track_contact=True):
        if step != self.last_step + 1:
            raise ValueError("Monitor requires every consecutive simulation step")
        if len(depths_mm) != 2 or len(normal_forces_n) != 2:
            raise ValueError("Expected one depth and force per finger")
        self.last_step = step
        finite = all(math.isfinite(float(x)) for x in (*depths_mm, *normal_forces_n))
        self.invalid_sensor_data |= not finite
        values = normal_forces_n if self.config.signal == "force" else depths_mm
        limit = (
            self.config.normal_force_per_pad_n
            if self.config.signal == "force"
            else self.config.max_depth_mm
        )
        for side, value in enumerate(values):
            self.unsafe_runs[side] = (
                self.unsafe_runs[side] + 1
                if limit is not None and math.isfinite(float(value)) and value > limit
                else 0
            )
            self.max_unsafe_runs[side] = max(
                self.max_unsafe_runs[side], self.unsafe_runs[side]
            )
            if self.unsafe_runs[side] == self.config.unsafe_consecutive_steps:
                self.unsafe_episode = True
                self.unsafe_event_count += 1
                self.events.append(
                    dict(
                        event="unsafe_window",
                        step=step,
                        finger=side,
                        signal=self.config.signal,
                        limit=limit,
                    )
                )
            threshold = (
                self.config.contact_off_mm
                if self.contact_active[side]
                else self.config.contact_on_mm
            )
            self.contact_active[side] = (
                math.isfinite(float(depths_mm[side])) and depths_mm[side] >= threshold
            )
        both = finite and all(self.contact_active)
        self.contact_streak = self.contact_streak + 1 if both else 0
        if (
            track_contact
            and self.contact_established_step is None
            and self.contact_streak >= self.config.contact_establish_steps
        ):
            self.contact_established_step = step
            self.events.append(dict(event="bilateral_contact_established", step=step))
        if track_contact and self.contact_established_step is not None:
            self.tracked_contact_steps += 1
            self.bilateral_contact_steps += int(both)
            if not both:
                self.contact_loss_steps += 1
                if self.first_contact_loss_step is None:
                    self.first_contact_loss_step = step
                    self.events.append(dict(event="bilateral_contact_lost", step=step))
        return dict(
            unsafe_consecutive_steps=self.unsafe_runs.copy(),
            unsafe_episode=self.unsafe_episode,
            bilateral_contact=both,
            contact_established_step=self.contact_established_step,
            contact_loss_steps=self.contact_loss_steps,
        )

    def summary(self):
        return dict(
            safety=asdict(self.config),
            unsafe_episode=self.unsafe_episode,
            unsafe_event_count=self.unsafe_event_count,
            max_unsafe_consecutive_steps=self.max_unsafe_runs.copy(),
            contact_established_step=self.contact_established_step,
            first_contact_loss_step=self.first_contact_loss_step,
            contact_loss_steps=self.contact_loss_steps,
            bilateral_contact_continuous=self.contact_established_step is not None
            and self.first_contact_loss_step is None,
            bilateral_contact_fraction=(
                self.bilateral_contact_steps / self.tracked_contact_steps
                if self.tracked_contact_steps
                else None
            ),
            invalid_sensor_data=self.invalid_sensor_data,
            events=self.events.copy(),
        )


@dataclass(frozen=True)
class SkillResult:
    success: bool
    failures: tuple[str, ...]
    steps: int
    simulated_seconds: float
    completion_step: int | None
    hold_time_s: float

    def __bool__(self):
        return self.success


class SkillCall:
    """Evaluator-owned call state. Never pass this object to a blind executor."""

    def __init__(
        self,
        *,
        skill,
        dt,
        goal,
        safety,
        evaluate_goal,
        max_steps,
        start_step=0,
        arm_id="franka",
        pad_ids=("left_pad", "right_pad"),
        require_bilateral_contact=True,
    ):
        if (
            type(max_steps) is not int
            or max_steps < 1
            or type(start_step) is not int
            or start_step < 0
            or not arm_id
            or len(pad_ids) != 2
            or len(set(pad_ids)) != 2
        ):
            raise ValueError(
                "Require a positive step budget and two distinct finger pads"
            )
        self.skill, self.dt, self.goal = skill, dt, deepcopy(goal)
        self.evaluate_goal, self.max_steps, self.start_step = (
            evaluate_goal,
            max_steps,
            start_step,
        )
        self.arm_id, self.pad_ids = arm_id, tuple(pad_ids)
        self.require_bilateral_contact = require_bilateral_contact
        self.hold = HoldProgress(dt, goal["hold_s"])
        self.monitor = CollectionMonitor(safety)
        self.stop_on_unsafe = True
        self.failures, self.metrics, self.history = set(), {}, []
        self.result = None

    def update(
        self,
        world_step,
        measurements,
        depths_mm,
        forces_n,
        *,
        failures=(),
        reference_ready=True,
        contact=None,
    ):
        if self.result is not None:
            return self.metrics
        step = world_step - self.start_step
        if contact is None:
            contact = self.monitor.update(step, depths_mm, forces_n)
        elif self.monitor.last_step != step:
            raise ValueError("Contact measurements must belong to this local step")
        status = self.evaluate_goal(measurements, self.goal)
        self.failures.update((*failures, *status.failures))
        if self.monitor.unsafe_episode and self.stop_on_unsafe:
            self.failures.add("unsafe_grasp_50_steps")
        if self.require_bilateral_contact and self.monitor.first_contact_loss_step is not None:
            self.failures.add("bilateral_contact_lost")
        if self.monitor.invalid_sensor_data:
            self.failures.add("invalid_tactile_data")
        eligible = bool(
            status.eligible
            and measurements.get("hold_ready", True)
            and (contact["bilateral_contact"] or not self.require_bilateral_contact)
            and reference_ready
            and not self.failures
        )
        self.hold.update(step, eligible)
        if step >= self.max_steps and not self.hold.success:
            self.failures.add("step_budget")
        self.metrics = dict(
            deepcopy(measurements),
            **contact,
            step=step,
            time_s=step * self.dt,
            world_step=world_step,
            arm_id=self.arm_id,
            pad_ids=list(self.pad_ids),
            hold_time_s=self.hold.hold_steps * self.dt,
            completion_step=self.hold.first_completion_step,
            goal_reached=status.reached,
            goal_checks=status.checks,
            failures=sorted(self.failures),
            task_success=bool(self.hold.success and not self.failures),
        )
        self.history.append(deepcopy(self.metrics))
        if self.failures:
            self.finish()
        return self.metrics

    def finish(self, reason=None):
        if reason:
            self.failures.add(reason)
        self.result = SkillResult(
            bool(self.hold.success and not self.failures),
            tuple(sorted(self.failures)),
            self.hold.last_step,
            self.hold.last_step * self.dt,
            self.hold.first_completion_step,
            self.hold.hold_steps * self.dt,
        )
        return self.result

    def feedback(self):
        """Only contact/termination feedback crosses the executor boundary."""
        return dict(
            contact_established=self.monitor.contact_established_step is not None,
            failed=bool(self.failures),
            done=self.result is not None,
            success=bool(self.result and self.result.success),
        )


from .action import Action


class SkillFailure(RuntimeError):
    pass


def wait(task, steps, *, opening_m=None, phase=None):
    if type(steps) is not int or steps < 0:
        raise ValueError("steps must be a nonnegative integer")
    obs = yield Action("observe")
    for _ in range(steps):
        command = {"opening_m": opening_m} if opening_m is not None else {}
        if phase is not None:
            command["phase"] = phase
        obs = yield Action("tick", **command)
    return obs


def tactile_depth(obs):
    values = np.asarray(obs["depth_mm"])
    if values.ndim < 2 or values.shape[0] != 2 or not np.isfinite(values).all():
        raise SkillFailure("invalid_tactile_data")
    return values.reshape(2, -1).max(axis=1)


def _gripper_control(task):
    control = dict(
        align_max_attempts=24,
        alignment_step_m=0.0005,
        align_steps=8,
        close_step_m=0.0001,
        close_pre_steps=5,
        close_update_steps=1,
    )
    collection = getattr(task.cfg, "collection_config", None) or {}
    control.update(collection.get("control", {}))
    return collection, control


def centerize_gripper(task, *, yaw=0.0, object_width_m=None):
    """Correct left/right asymmetry along the grasp closing axis."""
    obs = yield Action("observe")
    _, control = _gripper_control(task)
    target = np.asarray(obs["grasp_pose_wxyz"], dtype=float).copy()
    for _ in range(control["align_max_attempts"]):
        depths = tactile_depth(obs)
        limit = getattr(task.cfg, "xense_depth_limit_mm", 2.7)
        if depths.max() >= 0.8 * limit:
            return False
        if depths.max() <= 0.015 or abs(depths[0] - depths[1]) <= 0.035:
            return obs
        bound = control["alignment_step_m"]
        difference = (depths[0] - depths[1]) * .001
        if "tactile_surface_pose_wxyz" in obs:
            positions = np.asarray(obs["tactile_surface_pose_wxyz"])[:, :3]
            axis = positions[0] - positions[1]
            gap = float(np.linalg.norm(axis))
            axis /= gap
            # With one pad unloaded, indentation alone underestimates the
            # offset. The excess measured gap over the public object width
            # provides a conservative centering correction without its pose.
            if depths.min() <= .015 < depths.max():
                width = object_width_m if object_width_m is not None else task.object_info["dimensions_m"][1]
                distance = max(abs(difference), max(0., gap - width) / 2)
                difference = float(np.copysign(distance, difference))
        else:
            axis = np.array([math.sin(yaw), -math.cos(yaw), 0.0])
        correction = float(np.clip(difference, -bound, bound))
        target[:3] += correction * axis
        obs = yield Action(
            "move",
            target_pose=target.tolist(),
            frame="grasp",
            control="contact",
            steps=control["align_steps"],
            settle=False,
            phase="centerize",
        )
    return False


def adaptive_close_gripper(
    task,
    start=None,
    minimum=0.0,
    decrement=None,
    *,
    secure_opening=None,
    yaw=0.0,
    preload_depth_mm=None,
    object_width_m=None,
):
    collection, control = _gripper_control(task)
    deformable = collection.get("deformable", False)
    maximum = 2 * task._robot_manager.gripper_max_qpos
    if start is None:
        obs = yield Action("observe")
        start = obs["gripper_opening_m"]
    decrement = decrement or control["close_step_m"]
    if not 0 <= minimum <= start <= maximum or decrement <= 0:
        raise ValueError("Invalid opening range or close step")
    opening = start
    obs = yield from wait(
        task, control["close_pre_steps"], opening_m=opening, phase="close"
    )
    contact_steps = 0

    def contact_ready(observation):
        nonlocal contact_steps
        contact_steps = (
            contact_steps + 1
            if tactile_depth(observation).min()
            >= collection.get("contact_on_mm", 0.015)
            else 0
        )
        return observation.get(
            "contact_established",
            contact_steps >= collection.get("contact_establish_steps", 5),
        )

    ready = contact_ready(obs)
    while opening > minimum and not ready:
        depths = tactile_depth(obs)
        if not deformable:
            obs = yield from centerize_gripper(task, yaw=yaw, object_width_m=object_width_m)
            if obs is False:
                return False
            depths = tactile_depth(obs)
        increment = (
            max(decrement, 0.0002) if depths.max() < 0.005 else min(decrement, 0.00004)
        )
        opening = max(minimum, opening - increment)
        obs = yield from wait(
            task, control["close_update_steps"], opening_m=opening, phase="close"
        )
        ready = contact_ready(obs)
    if not ready:
        return False
    depth_limit = getattr(task.cfg, "xense_depth_limit_mm", None)
    if depth_limit is None:
        depth_limit = (
            task.cfg.contact_motion.max_depth_mm if task.cfg.contact_motion else 2.7
        )
    desired = min(
        (
            preload_depth_mm
            if preload_depth_mm is not None
            else control.get("preload_depth_mm", 0.10 if deformable else 0.15)
        ),
        depth_limit * 0.75,
    )
    while (
        tactile_depth(obs).min() < desired
        or (secure_opening is not None and opening > secure_opening)
    ) and opening > minimum:
        if tactile_depth(obs).max() >= depth_limit * 0.8:
            if secure_opening is not None and opening > secure_opening:
                raise SkillFailure("preload_blocked_by_depth_guard")
            break
        increment = min(decrement, 0.00004) if deformable else decrement
        opening = max(minimum, opening - increment)
        obs = yield from wait(
            task, control["close_update_steps"], opening_m=opening, phase="close"
        )
    return obs


def grasp_pose(task, xyz, yaw=0.0):
    base = task.cfg.collection_config["control"]["grasp_orientation_wxyz"]
    w, z = math.cos(yaw / 2), math.sin(yaw / 2)
    return [
        *xyz,
        w * base[0] - z * base[3],
        w * base[1] - z * base[2],
        w * base[2] + z * base[1],
        w * base[3] + z * base[0],
    ]


def grasp(task, *, close_gripper=True):
    """Shared visible-object approach; optional adaptive closure is composable."""
    obs = yield Action("observe")
    pose = obs["object_pose_wxyz"]
    yaw = math.atan2(
        2 * (pose[3] * pose[6] + pose[4] * pose[5]),
        1 - 2 * (pose[5] ** 2 + pose[6] ** 2),
    )
    entry = task.cfg.collection_config["objects"][task.cfg.object_asset]
    x, y, z = pose[:3]
    center = (x, y, z + entry["grasp_z_m"])
    control = task.cfg.collection_config["control"]
    height = max(
        control["approach_height_m"],
        center[2] + control.get("approach_clearance_m", 0.0),
    )
    obs = yield from task.atom.grasp_actor(
        task.prism, pre_dis=height - center[2], close_gripper=False, phase="approach"
    )
    if close_gripper:
        width = entry.get("grasp_width_m", task.object_info["dimensions_m"][1])
        obs = yield from adaptive_close_gripper(
            task,
            min((2 * task._robot_manager.gripper_max_qpos), width + 0.002),
            entry["min_opening_m"],
            secure_opening=(
                width * (1 - entry["preload_fraction"])
                if "preload_fraction" in entry
                else None
            ),
            yaw=yaw,
        )
        if obs is False:
            raise SkillFailure("bilateral_contact_not_found")
    return obs


def lift_hold(task, distance=None, *, tighten=False):
    obs = yield Action("observe")
    if not obs["contact_established"]:
        raise SkillFailure("bilateral_contact_not_found")
    if task.cfg.negative_control:
        yield from wait(task, 60, opening_m=(2 * task._robot_manager.gripper_max_qpos))
        return False
    control = task.cfg.collection_config["control"]
    pose = np.asarray(obs["grasp_pose_wxyz"], dtype=float).copy()
    start = pose[2]
    if control.get("continuous_lift_speed_m_s"):
        origin = task._robot_manager.get_ee_pose()
        travel = distance or control["lift_distance_m"]
        duration = 1.875 * travel / control["continuous_lift_speed_m_s"]

        def trajectory(observation, elapsed):
            fraction = min(1.0, elapsed / duration)
            fraction = fraction**3 * (10 - 15 * fraction + 6 * fraction**2)
            return origin.add_bias((0.0, 0.0, travel * fraction), coord="world")

        task.phase = "lift"
        reached = yield from follow(
            task,
            trajectory,
            duration=duration,
            timeout=12.0,
            linear_limit=0.012,
            angular_limit=0.1,
            phase="lift",
        )
        if not reached:
            raise SkillFailure("lift_tracking_timeout")
        return (
            yield from wait(
                task,
                math.ceil(
                    task.cfg.collection_config["goal"]["hold_s"] / task.cfg.sim.dt
                ),
                phase="hold",
            )
        ) is not False
    for height in np.linspace(
        start,
        start + (distance or control["lift_distance_m"]),
        control["lift_segments"] + 1,
    )[1:]:
        pose[2] = height
        obs = yield Action(
            "move",
            target_pose=pose.tolist(),
            frame="grasp",
            phase="lift",
            time_dilation_factor=control.get("lift_time_dilation_factor", 0.5),
        )
        if (
            tighten
            and float(np.linalg.norm(obs["flow_mm"], axis=-1).mean())
            > control["flow_tighten_threshold_mm"]
            and tactile_depth(obs).max() < task.cfg.xense_depth_limit_mm * 0.8
        ):
            opening = max(
                control["flow_tighten_min_opening_m"],
                obs["gripper_opening_m"] - control["flow_tighten_step_m"],
            )
            obs = yield from wait(task, 12, opening_m=opening)
    yield from wait(
        task,
        math.ceil(task.cfg.collection_config["goal"]["hold_s"] / task.cfg.sim.dt)
        + control.get("hold_extra_steps", 0),
        phase="hold",
    )
    return True


def probe(
    task,
    direction,
    *,
    step_m=0.001,
    max_travel_m=0.02,
    depth_threshold_mm=0.015,
    sensor_side=0,
    settle_steps=3,
    tracking_error_m=None,
    stable_steps=12,
    max_tracking_error_m=0.025,
    allow_reached=False,
    tag="probe",
):
    """Bounded contact probing; optionally require settled tracking resistance too."""
    if tracking_error_m is not None:
        return (
            yield from contact_probe(
                task,
                direction,
                max_travel_m=max_travel_m,
                tracking_error_m=tracking_error_m,
                depth_threshold_mm=depth_threshold_mm,
                sensor_side=sensor_side,
                stable_steps=stable_steps,
                max_tracking_error_m=max_tracking_error_m,
                settle_steps=settle_steps,
                allow_reached=allow_reached,
                tag=tag,
            )
        )
    direction = np.asarray(direction, dtype=float)
    if (
        direction.shape != (3,)
        or not np.isfinite(direction).all()
        or np.linalg.norm(direction) == 0
    ):
        raise ValueError("Require a finite nonzero direction")
    if (
        not 0 < step_m <= max_travel_m
        or sensor_side not in (0, 1)
        or depth_threshold_mm <= 0
    ):
        raise ValueError("Invalid probe bounds")
    direction /= np.linalg.norm(direction)
    obs = yield Action("observe")
    pose = np.asarray(obs["grasp_pose_wxyz"], dtype=float).copy()
    start = pose[:3].copy()
    for distance in np.arange(step_m, max_travel_m + step_m, step_m):
        if tactile_depth(obs)[sensor_side] >= depth_threshold_mm:
            return True
        pose[:3] = start + direction * min(float(distance), max_travel_m)
        obs = yield Action(
            "move",
            target_pose=pose.tolist(),
            frame="grasp",
            control="contact",
            steps=settle_steps,
            settle=False,
            phase="probe",
        )
    return bool(tactile_depth(obs)[sensor_side] >= depth_threshold_mm)


def blind_explore_goal(metrics, goal):
    return threshold_goal(
        metrics, height=("bottom_z_m", goal["bottom_z_m"]), strict_height=True
    )


def gentle_grasp_goal(metrics, goal):
    return threshold_goal(
        metrics,
        height=("lift_m", goal["lift_m"]),
        limits={"compression_ratio": (goal["max_compression_ratio"], "compression")},
    )


def stable_lift_goal(metrics, goal):
    return threshold_goal(
        metrics,
        height=("lift_m", goal["lift_m"]),
        limits={
            "slip_m": (goal["max_slip_m"], "slip"),
            "tilt_deg": (goal["max_tilt_deg"], "tilt"),
        },
    )


def blind_explore_grasp(task):
    """Run the dev search state machine through main's single Action executor."""
    from .blind_search import BlindSearch
    return (yield from BlindSearch(task).execute())


# Main's sensor-frame geometry and preload state. All control methods yield Action.
from .transforms import Pose
from scipy.spatial.transform import Rotation
from .cartesian_servo import CartesianServo, hold_twist, norm_limited_vector


class ContactFrame:
    def __init__(self, task, cfg):
        self.task, self.cfg = task, cfg
        self.servo = None
        self.offsets = {}
        self.side = 0
        self.reference_actor = None
        self.hold_pose = None

    def reset(self):
        self.servo = None
        self.offsets = {}
        self.hold_pose = None

    def sensor_pose(self, side):
        raw = self.task._xense_manager.last_gel_poses_xyzw[side]
        return Pose(raw[:3], raw[[6, 3, 4, 5]])

    def depths(self):
        return [float(np.max(f["depth_mm"])) for f in self.task._xense_manager.frames]

    def calibrate(self, side):
        self.offsets[side] = (
            np.linalg.inv(
                self.task._robot_manager.get_ee_pose().to_transformation_matrix()
            )
            @ self.sensor_pose(side).to_transformation_matrix()
        )

    def to_ee(self, target):
        side = target.sensor_side
        expected = target.properties.get("gripper_q_m")
        if expected is not None and not np.isclose(
            expected, self.task._robot_manager.get_gripper_qpos(), atol=0.001
        ):
            raise ValueError(
                "Annotated gripper opening differs from the current robot configuration"
            )
        if side not in self.offsets:
            self.calibrate(side)
        return Pose.from_matrix(
            target.get_pose().to_transformation_matrix()
            @ np.linalg.inv(self.offsets[side])
        )

    def guard(self):
        depths = self.depths()
        if not np.isfinite(depths).all():
            return "Non-finite tactile depth"
        if max(depths) > self.cfg.max_depth_mm:
            return "Depth reached upper control limit"
        return None

    def _record(self, tag, result):
        self.task.metadata.setdefault("skills", []).append(dict(tag=tag, **result))
        print(f"SKILL {tag}: {result}", flush=True)

    def move(
        self, target, *, tag, until=None, require_contact=False, clear_opposite=False
    ):
        task = self.task
        robot = task._robot_manager
        dt = task.cfg.sim.dt
        side = target.sensor_side
        if self.servo is None:
            self.servo = CartesianServo(robot, dt)
        if side not in self.offsets:
            self.calibrate(side)
        self.side = side
        self.reference_actor = target.actor
        start_sensor = self.sensor_pose(side)
        # Keep the interpolation in link coordinates so both pose and orientation
        # follow a moving articulation, without rewriting its physical state.
        actor = target.actor
        start = (
            np.linalg.inv(actor.get_pose(type="matrix"))
            @ start_sensor.to_transformation_matrix()
        )
        end = target.local_pose.to_transformation_matrix()
        delta = Rotation.from_matrix(end[:3, :3] @ start[:3, :3].T).as_rotvec()
        control_depth = target.properties.get("control_depth_mm")
        duration = max(
            2.0,
            np.linalg.norm(end[:3, 3] - start[:3, 3]) / self.cfg.linear_speed,
            np.linalg.norm(delta) / self.cfg.angular_speed,
        )
        quiet = condition_quiet = 0
        depth_control_engaged = False
        result = {}
        for tick in range(int((duration + 8) / dt)):
            task.phase = tag
            f = min(1.0, (tick + 1) * dt / duration)
            f = f * f * (3 - 2 * f)
            local = np.eye(4)
            local[:3, 3] = start[:3, 3] + f * (end[:3, 3] - start[:3, 3])
            local[:3, :3] = Rotation.from_rotvec(delta * f).as_matrix() @ start[:3, :3]
            world = actor.get_pose(type="matrix") @ local
            world[:3, 3] += f * np.asarray(target.offset_world)
            desired = Pose.from_matrix(world @ np.linalg.inv(self.offsets[side]))
            twist = hold_twist(robot.get_ee_pose(), desired, linear_limit=0.002)
            if control_depth is not None:
                sensor = self.sensor_pose(side)
                normal = sensor.R[:, 2]
                # +Z points into the gel, away from the object. Regulate only
                # the loaded pad; prying does not require equal pad depths.
                measured_depth = self.depths()[side]
                depth_control_engaged |= self.loaded(side, actor) or measured_depth > .015
                if depth_control_engaged:
                    speed = np.clip((measured_depth - control_depth) * 0.003, -0.001, 0.003)
                    if measured_depth > 1.6:
                        twist[3:] *= 0.0
                    offset = sensor.p - robot.get_ee_pose().p
                    # Approach along the pose path until contact is established;
                    # then regulate indentation while compensating wrist rotation.
                    gel_velocity = twist[:3] + np.cross(twist[3:], offset)
                    twist[:3] += normal * (speed - np.dot(gel_velocity, normal))
            yield Action("tick", arm=self.servo.target(twist))
            reason = self.guard()
            if reason:
                task.metadata["failure"] = reason
                self._record(tag, dict(reached=False, reason=reason))
                return False
            actual = self.sensor_pose(side)
            goal = target.get_pose()
            error = float(np.linalg.norm(actual.p - goal.p))
            angle = float(Rotation.from_matrix(actual.R @ goal.R.T).magnitude())
            depth = self.depths()
            loaded = self.loaded(side, actor)
            clear = not self.loaded(1 - side, actor) and depth[1 - side] < 0.05
            result = dict(
                position_error_m=error,
                rotation_error_rad=angle,
                depth_mm=depth,
                loaded=loaded,
                opposite_clear=clear,
            )
            condition_quiet = (
                condition_quiet + 1
                if until and until() and loaded and depth[side] > 0.05 and clear
                else 0
            )
            if condition_quiet >= 6:
                self._record(tag, dict(completed_by="condition", **result))
                return True
            position_error = error
            if control_depth is not None:
                offset = actual.p - goal.p
                normal = actual.R[:, 2]
                position_error = float(np.linalg.norm(offset - normal * np.dot(offset, normal)))
                result["tangential_error_m"] = position_error
            reached = (
                f >= 1
                and position_error < self.cfg.position_tolerance
                and angle < self.cfg.angle_tolerance
                and (control_depth is None or (loaded and abs(depth[side] - control_depth) < .25))
            )
            reached = (
                reached
                and (not require_contact or (loaded and depth[side] >= target.properties.get("min_contact_depth_mm", .05)))
                and (not clear_opposite or clear)
            )
            quiet = quiet + 1 if reached else 0
            if quiet >= 12:
                self._record(tag, dict(completed_by="pose", **result))
                return True
        task.metadata["failure"] = f"{tag}: contact target not reached"
        self._record(tag, dict(completed_by="timeout", **result))
        return False

    def loaded(self, side, actor):
        body = self.task.cfg.xense.finger_body_names[side]
        return self.task.contacts.loaded(body, "/" + actor.body_name + "/")

    def wait_pose(self, pose, tag):
        task = self.task
        robot = task._robot_manager
        dt = task.cfg.sim.dt
        quiet = 0
        previous = robot.get_ee_pose()
        for tick in range(1800):
            yield Action("tick")
            current = robot.get_ee_pose()
            speed = float(np.linalg.norm(current.p - previous.p) / dt)
            angular = float(
                Rotation.from_matrix(current.R @ previous.R.T).magnitude() / dt
            )
            previous = current
            error = float(np.linalg.norm(current.p - pose.p))
            joint_speed = float(
                robot.robot.data.joint_vel.torch[0, robot._arm_ids].abs().max()
            )
            quiet = (
                quiet + 1
                if error < 0.0015
                and speed < 0.0005
                and angular < 0.005
                and joint_speed < 0.002
                else 0
            )
            if quiet >= 24:
                self._record(tag, dict(position_error_m=error, settled=True))
                return True
        task.metadata["failure"] = f"{tag}: motion did not settle"
        self._record(tag, dict(position_error_m=error, settled=False))
        return False

    def probe_finished(self, tag):
        self.servo = self.task._contact_servo
        result = self.task.metadata["probes"][tag]
        if result.get("hold_target"):
            self.hold_pose = Pose.from_list(result["hold_target"])

    def lift(self, displacement, *, tag, until):
        robot = self.task._robot_manager
        dt = self.task.cfg.sim.dt
        start = robot.get_ee_pose()
        held = self.hold_pose or start
        goal = held.add_bias((0, 0, displacement), coord="world")
        duration = abs(displacement) / 0.002
        for tick in range(int((duration + 4) / dt)):
            self.task.phase = tag
            f = min(1.0, (tick + 1) * dt / duration)
            target = Pose(start.p + f * (goal.p - start.p), start.q)
            yield Action(
                "tick",
                arm=self.servo.target(
                    hold_twist(robot.get_ee_pose(), target, linear_limit=0.004)
                ),
            )
            reason = self.guard()
            if reason:
                self.task.metadata["failure"] = reason
                return False
            if until():
                self._record(tag, dict(completed_by="condition"))
                return True
        self.task.metadata["failure"] = tag + ": articulation did not open"
        return False

    def grasp_percent(self, actor):
        gel = self.sensor_pose(self.side)
        vertices, _ = actor.collision_mesh()
        pose = actor.get_pose()
        local = (vertices @ pose.R.T + pose.p - gel.p) @ gel.R
        band = local[(abs(local[:, 0]) < 0.009) & (abs(local[:, 1]) < 0.016)]
        thickness = float(
            np.clip(np.ptp(band[:, 2]) if len(band) > 2 else 0.020, 0.006, 0.026)
        )
        return (
            max(0.002, (thickness - 0.0015) / 2)
            / self.task._robot_manager.gripper_max_qpos
        )

    def close(self, action, tag):
        robot = self.task._robot_manager
        dt = self.task.cfg.sim.dt
        anchor = self.sensor_pose(self.side)
        sequence = robot.plan_gripper(
            action.target_gripper_pos,
            type="percent",
            steps=action.args.get("gripper_steps", 720),
        )
        previous = float(
            robot.robot.data.joint_pos_target.torch[0, robot._gripper_ids[0]]
        )
        for i in range(sequence["num_steps"]):
            current = float(sequence["position"][i][0])
            actual = self.sensor_pose(self.side)
            qdot = (current - previous) / dt
            previous = current
            twist = hold_twist(actual, anchor, linear_limit=0.015)
            twist[:3] = np.clip(twist[:3] - actual.R[:, 2] * qdot, -0.015, 0.015)
            yield Action(
                "tick", arm=self.servo.target(twist), gripper=sequence["position"][i]
            )
            reason = self.guard()
            if reason:
                self.task.metadata["failure"] = reason
                return False
        loaded = self.loaded(0, self.reference_actor) and self.loaded(
            1, self.reference_actor
        )
        self._record(tag, dict(bilateral_contact=loaded))
        if not loaded:
            self.task.metadata["failure"] = tag + ": no bilateral contact"
        return loaded

    def follow_joint(self, actor, role, opening, *, tag, control_depth_mm=None,
                     angle_lead_deg=None, timeout_s=None):
        robot = self.task._robot_manager
        dt = self.task.cfg.sim.dt
        if self.servo is None:
            self.servo = CartesianServo(robot, dt)
        relative = (
            np.linalg.inv(actor.links[role].get_pose(type="matrix"))
            @ robot.get_ee_pose().to_transformation_matrix()
        )
        start = actor.angle_deg()
        duration = max(1.0, abs(opening - start) / 1.2)
        lost_contact = 0
        tactile_unresolved_steps = 0
        for tick in range(int((timeout_s if timeout_s is not None else duration + 5) / dt)):
            self.task.phase = tag
            angle = min(opening + 1, start + (tick + 1) * dt * 1.2)
            if angle_lead_deg is not None:
                # Keep a bounded lead over the real hinge. A time-only arc
                # can run away from a lagging lid and pull the support pad off.
                angle = min(opening + 1, actor.angle_deg() + angle_lead_deg)
            target = Pose.from_matrix(
                actor.pose_at_angle(angle).to_transformation_matrix() @ relative
            )
            twist = hold_twist(robot.get_ee_pose(), target, linear_limit=0.008)
            if control_depth_mm is not None:
                sensor = self.sensor_pose(self.side)
                normal = sensor.R[:, 2]
                speed = np.clip((self.depths()[self.side] - control_depth_mm) * .003, -.001, .003)
                # This target moves the lid itself: retain the hinge path's
                # normal motion, then correct indentation relative to the lid.
                twist[:3] += normal * speed
            yield Action("tick", arm=self.servo.target(twist), phase=tag)
            reason = self.guard()
            if reason:
                self.task.metadata["failure"] = reason
                return False
            if control_depth_mm is not None:
                # Solver forces establish support. A low-load contact can fall
                # between tactile samples or within the physical contact gap.
                supported = self.loaded(self.side, actor.links[role])
                lost_contact = lost_contact + 1 if not supported else 0
                tactile_unresolved_steps += int(supported and self.depths()[self.side] < .015)
                self.task.metadata.setdefault("support_diagnostics", {})[tag] = dict(
                    tactile_unresolved_steps=tactile_unresolved_steps,
                    consecutive_force_contact_lost_steps=lost_contact)
                if lost_contact > 60:
                    self.task.metadata["failure"] = tag + ": lid support contact lost"
                    return False
            if actor.angle_deg() >= opening:
                self._record(tag, dict(opening_deg=actor.angle_deg(),
                                      tactile_unresolved_steps=tactile_unresolved_steps))
                return True
        self.task.metadata["failure"] = tag + ": hinge following timeout"
        return False

    def approach(self, target, *, tag="approach", hover=0.12):
        task = self.task
        exclusions = getattr(task, "_planning_exclude_actors", set())
        task._planning_exclude_actors = exclusions - {target.actor.cfg.name}
        try:
            yield Action(
                "move",
                target_pose=target.offset((0, -target.clearance - 0.015, hover)),
                settle=True,
            )
            return (
                yield Action(
                    "move",
                    target_pose=target.offset((0, -target.clearance, 0)),
                    settle=True,
                    time_dilation_factor=0.15,
                )
            )
        finally:
            task._planning_exclude_actors = exclusions

    def probe_local_z(self, travel, tag):
        direction = self.task._robot_manager.get_ee_pose().R[:, 2]
        if direction[2] > -0.2:
            raise ValueError("TCP +Z must point diagonally down")
        return (
            yield from contact_probe(
                self.task,
                direction=direction,
                max_travel_m=travel,
                tracking_error_m=0.0015,
                depth_threshold_mm=0.6,
                max_tracking_error_m=0.008,
                stable_steps=12,
                settle_steps=180,
                allow_reached=True,
                tag=tag,
            )
        )

    def regrasp(self, target):
        from dataclasses import replace

        actor = target.actor
        current = self.sensor_pose(target.sensor_side)
        release = replace(
            target,
            local_pose=Pose.from_matrix(
                np.linalg.inv(actor.get_pose(type="matrix"))
                @ current.add_bias(
                    (0, -0.04, 0), coord="world"
                ).to_transformation_matrix()
            ),
        )
        if (yield from self.move(release, tag="release")) is False:
            return False
        yield from self.approach(target, tag="grasp_precontact", hover=0.1)
        if (yield from self.move(target, tag="grasp_contact")) is False:
            return False
        return (
            yield from self.close(
                Action(
                    "gripper",
                    target_gripper_pos=self.grasp_percent(actor),
                    gripper_steps=720,
                ),
                "close",
            )
        )


def contact_guard(task):
    return task.contact_frame.guard() if getattr(task, "contact_frame", None) else None


def contact_probe(
    task,
    direction,
    *,
    max_travel_m,
    tracking_error_m=0.0015,
    depth_threshold_mm=0.6,
    sensor_side=0,
    stable_steps=12,
    max_tracking_error_m=0.008,
    settle_steps=180,
    allow_reached=False,
    tag="probe",
):
    robot = task._robot_manager
    start = robot.get_ee_pose()
    direction = np.asarray(direction, dtype=float)
    direction /= np.linalg.norm(direction)
    servo = CartesianServo(robot, task.cfg.sim.dt)
    task.contact_frame.servo = servo
    result = dict(triggered=False, samples=[], execution="continuous_servo",
        max_travel_m=max_travel_m, depth_threshold_mm=depth_threshold_mm)
    task.metadata.setdefault("probes", {})[tag] = result
    speed = 0.002
    streak = 0
    previous = start.p.copy()
    for tick in range(
        int(np.ceil(max_travel_m / (speed * task.cfg.sim.dt))) + settle_steps
    ):
        distance = min(max_travel_m, speed * task.cfg.sim.dt * (tick + 1))
        target = start.add_bias(direction * distance, coord="world")
        actual = robot.get_ee_pose()
        error = float(np.dot(target.p - actual.p, direction))
        twist = hold_twist(actual, start)
        twist[:3] -= direction * np.dot(twist[:3], direction)
        twist[:3] += direction * np.clip(
            (speed if distance < max_travel_m else 0) + error, 0, 0.004
        )
        yield Action("tick", arm=servo.target(twist), phase=tag + "_continuous")
        actual = robot.get_ee_pose()
        error = float(np.dot(target.p - actual.p, direction))
        depth = float(task._xense_manager.frames[sensor_side]["depth_mm"].max())
        velocity = float(np.linalg.norm(actual.p - previous) / task.cfg.sim.dt)
        previous = actual.p.copy()
        if (
            task.contact_frame.guard()
            or np.linalg.norm(target.p - actual.p) > max_tracking_error_m
        ):
            return False
        reached = (
            allow_reached
            and distance >= max_travel_m
            and np.linalg.norm(target.p - actual.p) < 0.001
        )
        streak = (
            streak + 1
            if (error >= tracking_error_m or reached)
            and depth >= depth_threshold_mm
            and velocity < 0.01
            else 0
        )
        sample = dict(
            travel_m=distance,
            tracking_error_m=error,
            depth_mm=depth,
            ee_speed_m_s=velocity,
        )
        if task.cfg.record_diagnostics:
            result["samples"].append(sample)
        else:
            result["samples"] = [sample]
        if streak >= stable_steps:
            held = actual.add_bias(direction * max(error, 0), coord="world")
            task.contact_frame.hold_pose = held
            result.update(
                triggered=True,
                hold_target=held.tolist(),
                reason="reached_and_depth" if reached else "blocked_and_depth",
            )
            return True
    return False


def follow(
    task,
    target_source,
    *,
    duration=None,
    timeout=8.0,
    until=None,
    linear_limit=0.006,
    angular_limit=0.04,
    velocity_limit=0.15,
    relative_pose=None,
    controlled_actor=None,
    initial_observation=None,
    phase=None,
    position_tolerance=0.003,
    angle_tolerance=0.03,
    position_gain=2.0,
    angle_gain=2.0,
    linear_norm_limit=False,
    acceleration_limit=0.5,
    jerk_limit=5.0,
):
    """Follow a target with continuous drives; tolerances use metres/radians.

    With controlled_actor, the target and speed limits apply to that actor's
    measured root. Map its twist to the wrist including the rotation lever arm.
    This uses physical grasp contact; it does not attach or reposition the actor.
    """
    obs = (
        initial_observation
        if initial_observation is not None
        else (yield Action("observe"))
    )
    servo = CartesianServo(
        task._robot_manager, task.cfg.sim.dt, velocity_limit=velocity_limit,
        acceleration_limit=acceleration_limit, jerk_limit=jerk_limit,
    )
    for tick in range(max(1, round(((duration or 0) + timeout) / task.cfg.sim.dt))):
        elapsed = tick * task.cfg.sim.dt
        if callable(target_source):
            target = target_source(obs, elapsed)
        elif hasattr(target_source, "sample"):
            target = target_source.sample(elapsed)
        else:
            target = target_source
        if hasattr(target, "sensor_side"):
            target = task.contact_frame.to_ee(target)
        elif hasattr(target, "get_pose"):
            target = target.get_pose()
        if relative_pose is not None:
            target = Pose.from_matrix(
                target.to_transformation_matrix()
                @ relative_pose.to_transformation_matrix()
            )
        hand = task._robot_manager.get_ee_pose()
        actual = controlled_actor.get_pose() if controlled_actor is not None else hand
        if until is not None and until(obs):
            return True
        error = np.linalg.norm(actual.p - target.p)
        angle = Rotation.from_matrix(target.R @ actual.R.T).magnitude()
        if ((duration is None or elapsed >= duration)
                and error < position_tolerance and angle < angle_tolerance):
            if until is None:
                return True
        twist = hold_twist(actual, target, linear_limit=linear_limit)
        linear = position_gain * (target.p - actual.p)
        if linear_norm_limit:
            twist[:3] = norm_limited_vector(linear, linear_limit)
        else:
            twist[:3] = np.clip(linear, -linear_limit, linear_limit)
        twist[3:] = np.clip(
            angle_gain * Rotation.from_matrix(target.R @ actual.R.T).as_rotvec(),
            -angular_limit,
            angular_limit,
        )
        if controlled_actor is not None:
            # v_hand = v_actor + omega x (p_hand - p_actor). Limiting the
            # wrist translation separately would swing the utensil backward.
            twist[:3] += np.cross(twist[3:], hand.p - actual.p)
        obs = yield Action(
            "tick", arm=servo.target(twist), **({"phase": phase} if phase else {})
        )
        if contact_guard(task):
            return False
    return False


def wipe(
    task,
    target_source,
    *,
    duration,
    target_force_n,
    force_reader,
    normal,
    tangent,
    max_indent_m=0.004,
):
    """Tangential path plus bounded feedback of real solved normal force."""
    servo = CartesianServo(
        task._robot_manager, task.cfg.sim.dt, velocity_limit=0.3, acceleration_limit=1.0
    )
    obs = yield Action("observe")
    indent = 0.0006
    steps = round(duration / task.cfg.sim.dt)
    for tick in range(steps):
        shift = 0.008 * 0.5 * (1 - np.cos(np.pi * tick / max(1, steps - 1)))
        indent = float(
            np.clip(
                indent + 0.005 * (target_force_n - force_reader(obs)) * task.cfg.sim.dt,
                -0.0003,
                max_indent_m,
            )
        )
        target = target_source(tangent * shift - normal * indent)
        actual = task._robot_manager.get_ee_pose()
        twist = np.r_[
            np.clip(4 * (target.p - actual.p), -0.035, 0.035),
            np.clip(
                4 * Rotation.from_matrix(target.R @ actual.R.T).as_rotvec(), -0.25, 0.25
            ),
        ]
        obs = yield Action("tick", arm=servo.target(twist))
    return True
