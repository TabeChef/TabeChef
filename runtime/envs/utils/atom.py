"""Tactile-free action primitives shared by migrated UniVTAC tasks."""

from __future__ import annotations
from typing import TYPE_CHECKING, Literal
import numpy as np
from .transforms import Pose, cal_quat_dis, get_place_pose

if TYPE_CHECKING:
    from ..actor import Actor
    from .._base_task import BaseTask

# End-effector orientations used by UniVTAC grasp selection (scalar-first wxyz).
GRASP_DIRECTION_DIC = {
    "left": [0, 0, 0, -1],
    "front_left": [-0.383, 0, 0, -0.924],
    "front": [-0.707, 0, 0, -0.707],
    "front_right": [-0.924, 0, 0, -0.383],
    "right": [-1, 0, 0, 0],
    "top_down": [-0.5, 0.5, -0.5, -0.5],
    "down_right": [-0.707, 0, -0.707, 0],
    "down_left": [0, 0.707, 0, -0.707],
    "top_down_little_left": [-0.353523, 0.61239, -0.353524, -0.61239],
    "top_down_little_right": [-0.61239, 0.353523, -0.61239, -0.353524],
    "left_arm_perf": [-0.853532, 0.146484, -0.353542, -0.3536],
    "right_arm_perf": [-0.353518, 0.353564, -0.14642, -0.853568],
}


from .action import Action


class Atom:
    """Construct geometric arm/gripper actions without policy or TacEx."""

    def __init__(self, task: "BaseTask"):
        self.task, self.robot = task, task._robot_manager

    def _ok(self):
        return bool(getattr(self.task, "plan_success", True))

    def get_grasp_pose(
        self, actor: "Actor", contact_point_id: int = 0, pre_dis: float = 0.0
    ):
        if not self._ok():
            return None
        points = actor.points.get("contact", [])
        pose = (
            actor.get_point("contact", contact_point_id, "pose")
            if points
            else actor.get_pose()
        )
        return pose.add_bias((0.0, 0.0, -pre_dis), coord="local")

    def choose_grasp_pose(
        self, actor: "Actor", pre_dis=0.1, target_dis=0.0, contact_point_id=None
    ):
        if not self._ok():
            return None, None
        if contact_point_id is None:
            candidates = list(actor.iter_point("contact"))
            ids = list(range(len(candidates)))
        else:
            ids = (
                [contact_point_id]
                if np.isscalar(contact_point_id)
                else list(contact_point_id)
            )
            candidates = [actor.get_point("contact", int(i), "pose") for i in ids]
        if not candidates:
            ids, candidates = [0], [actor.get_pose()]
        pref = (
            self.robot.get_grasp_perfect_direction()
            if hasattr(self.robot, "get_grasp_perfect_direction")
            else "top_down"
        )
        target_q = GRASP_DIRECTION_DIC.get(pref, GRASP_DIRECTION_DIC["top_down"])
        best = {
            "top": (None, None, float("inf")),
            "side": (None, None, float("inf")),
            "all": (None, None, float("inf")),
        }
        for i, candidate in zip(ids, candidates):
            pre_pose = candidate.add_bias((0.0, 0.0, -pre_dis), coord="local")
            pose = pre_pose.add_bias((0.0, 0.0, pre_dis - target_dis), coord="local")
            top_dis = cal_quat_dis(pose.q, GRASP_DIRECTION_DIC["top_down"])
            side_dis = cal_quat_dis(pose.q, target_q)
            score = 0.7 * top_dis + 0.3 * side_dis
            if top_dis < best["top"][2]:
                best["top"] = (pre_pose, pose, top_dis)
            if side_dis < best["side"][2]:
                best["side"] = (pre_pose, pose, side_dis)
            if score < best["all"][2]:
                best["all"] = (pre_pose, pose, score)
        if best["top"][2] < 0.15:
            return best["top"][:2]
        if best["side"][2] < 0.15:
            return best["side"][:2]
        return best["all"][:2]

    def grasp_actor(
        self,
        actor: "Actor",
        pre_dis=0.1,
        dis=0.0,
        gripper_pos=0.0,
        contact_point_id=None,
        close_gripper=True,
        **args,
    ):
        if not self._ok():
            return None
        pre_pose, grasp_pose = self.choose_grasp_pose(
            actor, pre_dis=pre_dis, target_dis=dis, contact_point_id=contact_point_id
        )
        if pre_dis > dis:
            yield Action(
                "move", target_pose=self.robot.gripper_center_to_ee(pre_pose), **args
            )
        obs = yield Action(
            "move", target_pose=self.robot.gripper_center_to_ee(grasp_pose), **args
        )
        if close_gripper:
            obs = yield from self.close_gripper(gripper_pos, **args)
        return obs

    def get_place_pose(
        self,
        actor: "Actor",
        target_pose: Pose,
        constrain="align",
        align_axis=None,
        actor_axis=np.array([1.0, 0.0, 0.0]),
        actor_axis_type="actor",
        functional_point_id=None,
        pre_dis=0.1,
        pre_dis_axis="grasp",
    ):
        """Compute the EE pose that carries actor to the requested object pose.

        target_pose is the *actor* destination pose, not an EE pose.  The
        current actor-to-EE relative transform is preserved in the calculation.
        """
        if not self._ok():
            return None
        actor_matrix = actor.get_pose().to_transformation_matrix()
        start = (
            actor.get_point("functional", functional_point_id, "pose")
            if functional_point_id is not None
            else actor.get_pose()
        )
        place = get_place_pose(
            start,
            target_pose,
            constrain=constrain,
            actor_axis=actor_axis,
            actor_axis_type=actor_axis_type,
            align_axis=align_axis,
        )
        start2target = place.R @ start.R.T
        target_point = start2target @ (actor_matrix[:3, 3] - start.p) + place.p
        ee_pose = self.robot.get_ee_pose()
        ee_rotation = ee_pose.R
        target_grasp_rotation = start2target @ ee_rotation
        grasp_offset = np.linalg.inv(ee_rotation) @ (actor_matrix[:3, 3] - ee_pose.p)
        grasp_bias = target_grasp_rotation @ grasp_offset
        if pre_dis_axis == "grasp":
            target_dis_vec = grasp_bias.copy()
        else:
            axis = (
                np.array([0.0, 0.0, 1.0])
                if pre_dis_axis == "fp"
                else np.asarray(pre_dis_axis, dtype=float).reshape(3)
            )
            target_dis_vec = target_pose.R @ axis
        if np.linalg.norm(target_dis_vec) < 1e-8:
            target_dis_vec = target_grasp_rotation[:, 2]
        target_dis_vec /= np.linalg.norm(target_dis_vec)
        return Pose(
            target_point - grasp_bias - pre_dis * target_dis_vec,
            Pose.from_matrix(
                np.block(
                    [
                        [target_grasp_rotation, np.zeros((3, 1))],
                        [np.zeros((1, 3)), np.ones((1, 1))],
                    ]
                )
            ).q,
        )

    def place_actor(
        self,
        actor: "Actor",
        target_pose: Pose,
        functional_point_id=None,
        pre_dis=0.1,
        dis=0.02,
        gripper_pos=1.0,
        is_open=True,
        **args,
    ):
        if not self._ok():
            return None
        place_pose = self.get_place_pose(
            actor,
            target_pose,
            functional_point_id=functional_point_id,
            pre_dis=dis,
            **args,
        )
        obs = yield Action(
            "move", target_pose=place_pose, pre_dis=pre_dis - dis, **args
        )
        if is_open:
            obs = yield from self.open_gripper(gripper_pos, **args)
        return obs

    def move_by_displacement(
        self,
        x=0.0,
        y=0.0,
        z=0.0,
        xyz_coord: Literal["world", "local"] | Pose = "world",
        rpy=None,
        rpy_coord: Literal["world", "local", "gripper"] | Pose = "local",
        **args,
    ):
        pose = self.robot.get_ee_pose().add_bias((x, y, z), coord=xyz_coord)
        if rpy is not None:
            if rpy_coord == "gripper":
                rpy_coord = self.robot.get_gripper_center_pose()
            pose = pose.add_rotation(rpy, coord=rpy_coord)
        return (yield Action("move", target_pose=pose, **args))

    def move_to_pose(
        self,
        target_pose,
        *,
        control="planner",
        settle=False,
        settle_with_contact_frame=True,
        require_contact=False,
        clear_opposite=False,
    ):
        if callable(target_pose):
            obs = yield Action("observe")
            target_pose = target_pose(obs)
        return (
            yield Action(
                "move",
                target_pose=target_pose,
                control=control,
                settle=settle,
                settle_with_contact_frame=settle_with_contact_frame,
                require_contact=require_contact,
                clear_opposite=clear_opposite,
            )
        )

    def approach(self, target, **kwargs):
        return (yield from self.task.contact_frame.approach(target, **kwargs))

    def probe_local_z(self, travel, tag):
        return (yield from self.task.contact_frame.probe_local_z(travel, tag))

    def regrasp(self, target):
        return (yield from self.task.contact_frame.regrasp(target))

    def follow_joint(self, actor, role, opening, *, tag):
        return (
            yield from self.task.contact_frame.follow_joint(
                actor, role, opening, tag=tag
            )
        )

    def lift(self, displacement, *, tag, until):
        return (
            yield from self.task.contact_frame.lift(displacement, tag=tag, until=until)
        )

    def probe(self, direction=(0, 1, 0), **kwargs):
        from .skill import probe

        return (yield from probe(self.task, direction, **kwargs))

    def follow(self, target_source, **kwargs):
        from .skill import follow

        return (yield from follow(self.task, target_source, **kwargs))

    def close_gripper(self, pos=0.0, **args):
        return (yield Action("close", target_gripper_pos=pos, **args))

    def open_gripper(self, pos=1.0, **args):
        return (yield Action("open", target_gripper_pos=pos, **args))

    def back_to_origin(self):
        return (yield Action("move", target_pose=self.robot.origin_pose))

    def get_arm_pose(self):
        return self.robot.get_ee_pose()
