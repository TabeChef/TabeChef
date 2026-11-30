"""Expand skill actions into commands for individual outer simulation steps."""

from dataclasses import dataclass
import numpy as np
from .action import Action


@dataclass
class MotionCfg:
    linear_speed: float = 0.002
    angular_speed: float = 0.025
    position_tolerance: float = 0.0005
    angle_tolerance: float = 0.01
    max_depth_mm: float = 2.7


class MotionError(RuntimeError):
    pass


def move(task, skill, *, tag="move", **defaults):
    """Synchronously consume a skill, execute its Actions, and send observations.

    Task code calls move normally. Only skill implementations contain yield.
    The episode observer checks/records each physics tick, including ticks
    inside a long planner trajectory. An observer exception unwinds all skills.
    """
    iterator = iter(skill)
    observation = task._get_observations()
    try:
        try:
            action = next(iterator)
        except StopIteration as result:
            return result.value
        while True:
            if not isinstance(action, Action):
                raise TypeError("Skills must yield Action")
            if action.action != "observe":
                task.phase = action.args.get("phase", tag)
                ticks = expand(task, action, **defaults)
                try:
                    command = next(ticks)
                    while True:
                        observation = task.step_action(command)
                        observer = getattr(task, "_step_observer", None)
                        if observer is not None:
                            observer(observation)
                        observation = task._get_observations()
                        try:
                            command = ticks.send(observation)
                        except StopIteration as result:
                            observation = result.value
                            break
                finally:
                    ticks.close()
            try:
                action = iterator.send(observation)
            except StopIteration as result:
                return result.value
    finally:
        iterator.close()


def expand(task, action, **defaults):
    if action.action == "tick":
        return (yield action)
    manager = task._robot_manager
    options = dict(defaults, **action.args)
    arm = gripper = None
    if action.action in ("move", "all"):
        target = action.target_pose
        if options.get("control") == "contact" and hasattr(target, "sensor_side"):
            return (
                yield from task.contact_frame.move(
                    target,
                    tag=task.phase,
                    until=options.get("until"),
                    require_contact=options.get("require_contact", False),
                    clear_opposite=options.get("clear_opposite", False),
                )
            )
        if hasattr(target, "sensor_side"):
            target = task.contact_frame.to_ee(target)
        if options.get("frame") == "grasp":
            from .transforms import Pose

            target = manager.gripper_center_to_ee(Pose.from_list(target))
        if options.get("control") == "contact":
            from .cartesian_servo import CartesianServo, hold_twist

            servo = getattr(task, "_contact_servo", None)
            if servo is None:
                servo = task._contact_servo = CartesianServo(manager, task.cfg.sim.dt)
            for _ in range(options.get("steps", 12)):
                twist = hold_twist(manager.get_ee_pose(), target, linear_limit=0.005)
                observation = yield Action("tick", arm=servo.target(twist))
            return observation
        else:
            arm = manager.plan_arm(
                target,
                **{
                    key: options.get(key)
                    for key in ("pre_dis", "constraint_pose", "time_dilation_factor")
                },
            )
        if arm.get("status") == "Fail" or arm.get("num_steps", 0) < 1:
            task.plan_success = False
            status = arm.get("planner_status")
            suffix = f" ({status})" if status else ""
            raise MotionError(f"{task.phase}: planning failed{suffix}")
    if action.action == "gripper" and options.get("hold_contact"):
        return (yield from task.contact_frame.close(action, task.phase))
    if action.action in ("gripper", "all"):
        gripper = manager.plan_gripper(
            action.target_gripper_pos,
            type="percent",
            steps=options.get("gripper_steps", 60),
        )
    lengths = [sequence["num_steps"] for sequence in (arm, gripper) if sequence]
    if not lengths or max(lengths) < 1:
        raise MotionError("Empty action trajectory")
    for index in range(max(lengths)):
        command = {}
        for name, sequence in (("arm", arm), ("gripper", gripper)):
            if sequence:
                row = min(index, sequence["num_steps"] - 1)
                command[name] = sequence["position"][row]
                velocities = sequence.get("velocity")
                if velocities is not None:
                    command[name + "_velocity"] = (
                        velocities[row]
                        if index < sequence["num_steps"]
                        else velocities[row] * 0
                    )
        observation = yield Action("tick", **command)
    if arm:
        task._contact_servo = None
        if getattr(task, "contact_frame", None):
            task.contact_frame.servo = None
        # Hold the final arm target rather than leaving its trajectory velocity.
        observation = yield Action(
            "tick", arm=arm["position"][-1], arm_velocity=arm["position"][-1] * 0
        )
        if options.get("settle", True):
            if options.get("settle_with_contact_frame", True) and getattr(task, "contact_frame", None) and not getattr(
                task.cfg, "collection_config", None
            ):
                return (yield from task.contact_frame.wait_pose(target, task.phase))
            control = getattr(task.cfg, "collection_config", None) or {}
            control = control.get("control", {})
            stable = 0
            for _ in range(control.get("arrival_max_steps", 360)):
                actual = manager.get_ee_pose()
                error = float(np.linalg.norm(actual.p - target.p))
                angle = float(
                    np.arccos(np.clip((np.trace(actual.R.T @ target.R) - 1) / 2, -1, 1))
                )
                speed = float(
                    manager.robot.data.joint_vel.torch[0, manager._arm_ids].abs().max()
                )
                stable = (
                    stable + 1
                    if error < 0.002
                    and angle < 0.02
                    and speed < control.get("arrival_speed_rad_s", 0.01)
                    else 0
                )
                if stable >= control.get("arrival_stable_steps", 3):
                    break
                observation = yield Action("tick")
            else:
                if error > 0.005 or angle > 0.05 or speed > 0.1:
                    from .skill import follow

                    task.metadata.setdefault("tracking_fallback", []).append(dict(
                        phase=task.phase, target_pose_wxyz=target.tolist(),
                        actual_pose_wxyz=actual.tolist(), position_error_m=error,
                        orientation_error_rad=angle, max_joint_speed_rad_s=speed))

                    reached = yield from follow(
                        task,
                        target,
                        timeout=8.0,
                        linear_limit=0.025,
                        angular_limit=0.15,
                        initial_observation=observation,
                    )
                    if not reached:
                        raise MotionError(
                            f"{task.phase}: arrival did not converge (position={error:.5f}, angle={angle:.4f}, speed={speed:.4f})"
                        )
                    observation = task._get_observations()
            # The fallback servo may have changed the measured endpoint.
            actual = manager.get_ee_pose()
            error = float(np.linalg.norm(actual.p - target.p))
            angle = float(np.arccos(np.clip((np.trace(actual.R.T @ target.R) - 1) / 2, -1, 1)))
            speed = float(manager.robot.data.joint_vel.torch[0, manager._arm_ids].abs().max())
            task.metadata.setdefault("tracking", []).append(
                dict(
                    phase=task.phase,
                    position_error_m=error,
                    rotation_error_rad=angle,
                    joint_speed_rad_s=speed,
                )
            )
    return observation
