#!/usr/bin/env python3
"""CuRobo websocket service, run in the dedicated curobo Conda environment.

Protocol v1: all poses use robot-base coordinates and scalar-first quaternions.
Only one MotionGen call runs at a time; no Isaac/Kit imports are required.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROBOT_YAML = REPO_ROOT / "assets/embodiments/franka/curobo.yml"


def vector(value, size, name):
    array = np.asarray(value, dtype=float)
    if array.shape != (size,) or not np.isfinite(array).all():
        raise ValueError(f"{name} must contain {size} finite numbers")
    return array.tolist()


def pose(value):
    value = vector(value, 7, "pose")
    if not np.isclose(np.linalg.norm(value[3:]), 1., atol=1e-3):
        raise ValueError("pose quaternion must be normalized (wxyz)")
    return value


class CuroboService:
    def __init__(self, robot_yaml: Path, device="cuda:0", dt=1. / 120.):
        if not torch.cuda.is_available():
            raise RuntimeError("CuRobo server requires a CUDA device")
        from curobo.geom.sdf.world import CollisionCheckerType
        from curobo.geom.types import WorldConfig
        from curobo.types.base import TensorDeviceType
        from curobo.types.math import Pose
        from curobo.types.robot import JointState
        from curobo.wrap.reacher.motion_gen import MotionGen, MotionGenConfig, MotionGenPlanConfig, PoseCostMetric

        self.WorldConfig, self.Pose, self.JointState = WorldConfig, Pose, JointState
        self.PlanConfig, self.PoseCostMetric = MotionGenPlanConfig, PoseCostMetric
        self.tensor_args = TensorDeviceType(device=torch.device(device))
        self.dt = dt
        with robot_yaml.open() as stream:
            config = yaml.safe_load(stream)
        kinematics = config["robot_cfg"]["kinematics"]
        for key in ("urdf_path", "collision_spheres"):
            path = Path(kinematics[key])
            if not path.is_absolute():
                kinematics[key] = str((robot_yaml.parent / path).resolve())
        self.active_joints = kinematics["cspace"]["joint_names"]
        self.frame_bias = np.asarray(config.get("planner", {}).get("frame_bias", [0., 0., 0.]))
        # A remote world replaces this initial empty world on every request.
        initial_world = WorldConfig.from_dict({"cuboid": {"initial": {
            "dims": [.01, .01, .01], "pose": [100., 100., -100., 1., 0., 0., 0.]}}})
        cfg = MotionGenConfig.load_from_robot_config(
            robot_cfg=config, world_model=initial_world, tensor_args=self.tensor_args,
            interpolation_dt=dt, position_threshold=.001, rotation_threshold=.01,
            high_precision=True, grad_trajopt_iters=200, finetune_trajopt_iters=300,
            collision_checker_type=CollisionCheckerType.MESH,
            collision_cache={"obb": 32, "mesh": 32}, use_cuda_graph=False,
        )
        self.motion_gen = MotionGen(cfg)
        self.motion_gen.warmup()
        self.planning_settings = dict(high_precision=True, position_threshold_m=.001,
                                      rotation_threshold_rad=.01, grad_trajopt_iters=200,
                                      finetune_trajopt_iters=300, robot_yaml=str(robot_yaml.resolve()))

    def _world(self, data):
        if not isinstance(data, dict) or set(data) - {"cuboid", "mesh"}:
            raise ValueError("world must contain cuboid/mesh mappings")
        for kind, obstacles in data.items():
            if not isinstance(obstacles, dict) or len(obstacles) > 32:
                raise ValueError("world supports at most 32 obstacles per type")
            for name, item in obstacles.items():
                pose(item["pose"])
                if kind == "cuboid":
                    if min(vector(item["dims"], 3, "dims")) <= 0:
                        raise ValueError("cuboid dimensions must be positive")
                else:
                    vertices = np.asarray(item["vertices"], dtype=float)
                    faces = np.asarray(item["faces"])
                    if vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all():
                        raise ValueError("mesh vertices must be finite Nx3")
                    if faces.ndim != 2 or faces.shape[1] != 3 or not np.issubdtype(faces.dtype, np.integer):
                        raise ValueError("mesh faces must be integer Nx3")
                    if not len(faces) or faces.min() < 0 or faces.max() >= len(vertices):
                        raise ValueError("invalid mesh face indices")
                    if set(item) - {"pose", "vertices", "faces"}:
                        raise ValueError("remote mesh must be inline geometry")
        return self.WorldConfig.from_dict(data)

    def plan(self, request):
        if request.get("joint_names") != self.active_joints:
            raise ValueError("joint_names must match server cspace order")
        if not math.isclose(float(request["dt"]), self.dt, abs_tol=1e-8):
            raise ValueError(f"dt mismatch: server uses {self.dt}; restart with --dt")
        qpos = vector(request["qpos"], len(self.active_joints), "qpos")
        target = pose(request["target_pose"])
        target[:3] = (np.asarray(target[:3]) + self.frame_bias).tolist()
        dilation = float(request.get("time_dilation_factor", 1.))
        if not 0 < dilation <= 1:
            raise ValueError("time_dilation_factor must be in (0, 1]")
        pre_dis = request.get("pre_dis")
        if pre_dis is not None and not math.isfinite(float(pre_dis)):
            raise ValueError("pre_dis must be finite")
        constraint = request.get("constraint_pose")
        config = self.PlanConfig(max_attempts=10, time_dilation_factor=dilation)
        if constraint is not None:
            metric = dict(hold_partial_pose=True, hold_vec_weight=self.tensor_args.to_device(vector(constraint, 6, "constraint_pose")))
            if pre_dis is not None:
                metric["offset_position"] = self.tensor_args.to_device([0., 0., pre_dis])
                metric["offset_tstep_fraction"] = .6
            config.pose_cost_metric = self.PoseCostMetric(**metric)
        elif pre_dis not in (None, 0.):
            config.pose_cost_metric = self.PoseCostMetric.create_grasp_approach_metric(
                offset_position=pre_dis, tstep_fraction=.6, linear_axis=2, tensor_args=self.tensor_args)
        self.motion_gen.reset()
        self.motion_gen.clear_world_cache()
        self.motion_gen.update_world(self._world(request["world"]))
        start = self.JointState.from_position(self.tensor_args.to_device([qpos]), joint_names=self.active_joints)
        goal = self.Pose.from_list(target, tensor_args=self.tensor_args)
        try:
            result = self.motion_gen.plan_single(start, goal, config)
        finally:
            self.motion_gen.update_pose_cost_metric(self.PoseCostMetric.reset_metric())
        success = bool(result.success.item())
        if not success:
            return {"ok": True, "success": False, "status": str(result.status)}
        trajectory = result.get_interpolated_plan().get_ordered_joint_state(self.active_joints)
        position = trajectory.position.detach().cpu()
        velocity = trajectory.velocity.detach().cpu() if trajectory.velocity is not None else torch.zeros_like(position)
        if position.ndim == 3:
            position, velocity = position[0], velocity[0]
        if not torch.isfinite(position).all() or not torch.isfinite(velocity).all():
            raise RuntimeError("CuRobo returned a non-finite trajectory")
        return {"ok": True, "success": True, "position": position.tolist(), "velocity": velocity.tolist(), "dt": self.dt}


async def serve_service(args):
    from websockets.asyncio.server import serve
    # Keep all CUDA work on one worker and leave the event loop free for pings.
    loop = asyncio.get_running_loop()
    with ThreadPoolExecutor(max_workers=1) as worker:
        service = await loop.run_in_executor(worker, lambda: CuroboService(args.robot_yaml, args.device, args.dt))

        async def handler(websocket):
            async for raw in websocket:
                request = {}
                try:
                    request = json.loads(raw)
                    if not isinstance(request, dict):
                        raise ValueError("request must be an object")
                    if request.get("version") != 1 or not isinstance(request.get("request_id"), str):
                        raise ValueError("version=1 and string request_id required")
                    if request.get("op") == "health":
                        response = {"ok": True, "joint_names": service.active_joints, "dt": service.dt,
                                    "planning_settings": service.planning_settings}
                    elif request.get("op") == "plan":
                        response = await loop.run_in_executor(worker, service.plan, request)
                    else:
                        raise ValueError("unsupported operation")
                except Exception as exc:
                    response = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
                response.update(version=1, request_id=request.get("request_id") if isinstance(request, dict) else None)
                await websocket.send(json.dumps(response, allow_nan=False))

        async with serve(handler, args.host, args.port, max_size=64 * 1024 * 1024):
            print(f"CUROBO_SERVER_READY ws://{args.host}:{args.port}", flush=True)
            await asyncio.Future()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--robot-yaml", type=Path, default=DEFAULT_ROBOT_YAML)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dt", type=float, default=1. / 120.)
    args = parser.parse_args()
    if not math.isfinite(args.dt) or args.dt <= 0:
        parser.error("--dt must be positive and finite")
    asyncio.run(serve_service(args))


if __name__ == "__main__":
    main()
