"""CuRobo MotionGen adapter for a single Isaac Lab rigid-body scene.

All public targets are panda_hand poses in world coordinates. CuRobo receives
poses and obstacle geometry expressed relative to the robot base link.
"""
from __future__ import annotations

from pathlib import Path
import os
import sys
import torch
import yaml
from isaaclab.utils import configclass
from ..utils.transforms import Pose


@configclass
class CuroboPlannerCfg:
    dt: float = 1.0 / 120.0
    yaml_path: str | None = None
    all_joints_name: list[str] | None = None
    active_joints_name: list[str] | None = None
    time_dilation_factor: float = 1.0
    use_cuda_graph: bool = True


class CuroboPlanner:
    backend = "curobo"

    def __init__(self, task, cfg: CuroboPlannerCfg, robot_origin_pose: Pose):
        source_root = Path(os.environ['CUROBO_SRC']) / 'src' if os.environ.get('CUROBO_SRC') else None
        if source_root is not None and source_root.is_dir() and str(source_root) not in sys.path:
            sys.path.insert(0, str(source_root))
        try:
            from curobo.geom.sdf.world import CollisionCheckerType
            from curobo.geom.types import Cuboid, Mesh, WorldConfig
            from curobo.types.base import TensorDeviceType
            from curobo.types.math import Pose as CuroboPose
            from curobo.types.robot import JointState
            from curobo.wrap.reacher.motion_gen import MotionGen, MotionGenConfig, MotionGenPlanConfig, PoseCostMetric
        except (ImportError, RuntimeError) as exc:
            raise RuntimeError(
                "CuRobo could not load in isaac61. Run scripts/install_curobo_env.sh, "
                "use the project collection launcher and set "
                "RobotCfg.curobo_backend='websocket'; no substitute trajectory is generated."
            ) from exc
        self.task, self.cfg = task, cfg
        self.robot_origin_pose = robot_origin_pose
        self.tensor_args = TensorDeviceType(device=task.device)
        self.JointState, self.CuroboPose = JointState, CuroboPose
        self.MotionGenPlanConfig, self.PoseCostMetric = MotionGenPlanConfig, PoseCostMetric
        self.Cuboid, self.Mesh, self.WorldConfig = Cuboid, Mesh, WorldConfig
        self.mesh_cache = {}
        self.all_joints = cfg.all_joints_name or []
        self.active_joints = cfg.active_joints_name or []
        self.joint_indices = [self.all_joints.index(name) for name in self.active_joints]
        yaml_path = Path(cfg.yaml_path)
        with yaml_path.open() as stream:
            config = yaml.safe_load(stream)
        kinematics = config["robot_cfg"]["kinematics"]
        for name in ("urdf_path", "collision_spheres"):
            path = Path(kinematics[name])
            if not path.is_absolute():
                kinematics[name] = str((yaml_path.parent / path).resolve())
        self.frame_bias = config.get("planner", {}).get("frame_bias", [0., 0., 0.])
        motion_cfg = MotionGenConfig.load_from_robot_config(
            robot_cfg=config, world_model=self.get_world(),
            tensor_args=self.tensor_args, interpolation_dt=cfg.dt,
            position_threshold=0.001, rotation_threshold=0.01,
            high_precision=True, grad_trajopt_iters=200, finetune_trajopt_iters=300,
            collision_checker_type=CollisionCheckerType.MESH,
            collision_cache={"obb": 16, "mesh": max(16, len(task._actor_manager.actors) + 4)},
            use_cuda_graph=cfg.use_cuda_graph,
        )
        self.motion_gen = MotionGen(motion_cfg)
        self.motion_gen.warmup()

    def get_world(self):
        from ..environment import planning_floor_height

        base = self.task._robot_manager.get_curobo_base_pose()
        ground = self.Cuboid(name="ground", dims=[4., 4., 0.1],
                            pose=Pose((0., 0., planning_floor_height(self.task) - 0.05)).rebase(base).tolist())
        world = self.WorldConfig(cuboid=[ground], mesh=[])
        for name, actor in self.task._actor_manager.actors.items():
            if name in getattr(self.task, "_planning_exclude_actors", set()):
                continue
            spawn = actor.cfg.object_cfg.spawn
            pose = actor.get_pose().rebase(base)
            if hasattr(spawn, "size") and not getattr(actor, "deformable", False):
                world.add_obstacle(self.Cuboid(name=name, dims=list(spawn.size), pose=pose.tolist()))
            else:
                if getattr(actor, "deformable", False) or name not in self.mesh_cache:
                    self.mesh_cache[name] = actor.collision_mesh()
                vertices, faces = self.mesh_cache[name]
                world.add_obstacle(self.Mesh(name=name, vertices=vertices, faces=faces, pose=pose.tolist()))
        for name, obstacle in getattr(self.task, "planning_obstacles", {}).items():
            world.add_obstacle(self.Mesh(name=name, vertices=obstacle["vertices"], faces=obstacle["faces"],
                                        pose=Pose.from_list(obstacle["pose"]).rebase(base).tolist()))
        return world

    def reset(self):
        self.motion_gen.reset()

    def plan_path(self, curr_joint_pos, curr_joint_vel, target_ee_pose,
                  pre_dis=None, constraint_pose=None, time_dilation_factor=None):
        self.motion_gen.clear_world_cache()
        self.motion_gen.update_world(self.get_world())
        target = target_ee_pose.rebase(self.task._robot_manager.get_curobo_base_pose())
        target = target.add_bias(self.frame_bias, coord="world")
        goal = self.CuroboPose.from_list(target.tolist(), tensor_args=self.tensor_args)
        position = curr_joint_pos.reshape(-1)[self.joint_indices].reshape(1, -1).contiguous()
        # Plans start at rest: the previous trajectory is settled before replanning.
        start = self.JointState.from_position(position, joint_names=self.active_joints)
        dilation = self.cfg.time_dilation_factor if time_dilation_factor is None else time_dilation_factor
        if not 0 < dilation <= 1:
            raise ValueError("time_dilation_factor must be in (0, 1]")
        config = self.MotionGenPlanConfig(max_attempts=10, time_dilation_factor=dilation)
        if constraint_pose is not None:
            metric_args = dict(hold_partial_pose=True, hold_vec_weight=self.tensor_args.to_device(constraint_pose))
            if pre_dis is not None:
                metric_args["offset_position"] = self.tensor_args.to_device([0., 0., pre_dis])
                metric_args["offset_tstep_fraction"] = .6
            config.pose_cost_metric = self.PoseCostMetric(**metric_args)
        elif pre_dis not in (None, 0.):
            config.pose_cost_metric = self.PoseCostMetric.create_grasp_approach_metric(
                offset_position=pre_dis, tstep_fraction=0.6, linear_axis=2, tensor_args=self.tensor_args)
        try:
            return self.motion_gen.plan_single(start, goal, config)
        finally:
            self.motion_gen.update_pose_cost_metric(self.PoseCostMetric.reset_metric())
