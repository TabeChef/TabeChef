"""Synchronous websocket client for the optional out-of-process CuRobo backend."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from typing import Any
from uuid import uuid4

import torch

from ..utils.transforms import Pose


@dataclass
class _InterpolatedPlan:
    position: torch.Tensor
    velocity: torch.Tensor


@dataclass
class RemotePlanResult:
    success: torch.Tensor
    interpolated_plan: _InterpolatedPlan | None
    status: str | None = None


class CuroboWebsocketClient:
    """Adapter with the same ``plan_path`` result shape as ``CuroboPlanner``.

    Uses ``websockets``' synchronous API without importing CuRobo or its CUDA
    extensions. Joint order and obstacle coordinates match the local planner.
    """

    backend = "curobo-websocket"

    def __init__(
        self, task, url: str, timeout: float = 120.0, *,
        all_joint_names: list[str], active_joint_names: list[str],
        dt: float, time_dilation_factor: float = 1.0,
    ):
        self.task = task
        self.url = url
        self.timeout = float(timeout)
        self.all_joint_names = list(all_joint_names)
        self.active_joint_names = list(active_joint_names)
        if len(set(self.all_joint_names)) != len(self.all_joint_names):
            raise ValueError("all_joint_names must be unique")
        if len(self.active_joint_names) != 7 or len(set(self.active_joint_names)) != 7:
            raise ValueError("Franka planning requires seven unique arm joint names")
        self.joint_indices = [self.all_joint_names.index(name) for name in self.active_joint_names]
        self.dt = float(dt)
        self.time_dilation_factor = float(time_dilation_factor)
        if not math.isfinite(self.dt) or self.dt <= 0:
            raise ValueError("dt must be finite and positive")
        if not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError("timeout must be finite and positive")
        self._mesh_cache = {}

    def _world_payload(self, root: Pose) -> dict[str, dict[str, Any]]:
        from ..environment import planning_floor_height

        world = {
            "cuboid": {"ground": {"dims": [4., 4., 0.1],
                "pose": Pose((0., 0., planning_floor_height(self.task) - 0.05)).rebase(root).tolist()}},
            "mesh": {},
        }
        for name, actor in self.task._actor_manager.actors.items():
            if name in getattr(self.task, "_planning_exclude_actors", set()):
                continue
            spawn = actor.cfg.object_cfg.spawn
            pose = actor.get_pose().rebase(root)
            if name == "ground":
                raise ValueError("Actor name 'ground' is reserved for the planning floor")
            if hasattr(spawn, "size") and not getattr(actor, "deformable", False):
                world["cuboid"][name] = {"dims": list(spawn.size), "pose": pose.tolist()}
            else:
                if (getattr(actor, "deformable", False) or name not in self._mesh_cache
                        or self._mesh_cache[name][0] is not actor):
                    vertices, faces = actor.collision_mesh()
                    self._mesh_cache[name] = (actor, vertices.tolist(), faces.tolist())
                _, vertices, faces = self._mesh_cache[name]
                world["mesh"][name] = {"vertices": vertices, "faces": faces, "pose": pose.tolist()}
        for name, obstacle in getattr(self.task, "planning_obstacles", {}).items():
            world["mesh"][name] = dict(obstacle, pose=Pose.from_list(obstacle["pose"]).rebase(root).tolist())
        return world

    def plan_path(
        self,
        curr_joint_pos: torch.Tensor,
        curr_joint_vel: torch.Tensor,
        target_ee_pose: Pose,
        pre_dis=None,
        constraint_pose=None,
        time_dilation_factor=None,
    ) -> RemotePlanResult:
        try:
            from websockets.sync.client import connect
        except ImportError as exc:  # pragma: no cover - environment specific
            raise RuntimeError("Isaac61 缺少 websockets，请先安装 websocket 客户端依赖") from exc

        root = self.task._robot_manager.get_curobo_base_pose()
        current = curr_joint_pos.detach().reshape(-1)
        if current.numel() != len(self.all_joint_names):
            raise ValueError("Current joint state does not match the robot joint names")
        # Match local MotionGen behavior: each trajectory starts at rest.
        qpos = current[self.joint_indices].cpu().tolist()
        dilation = self.time_dilation_factor if time_dilation_factor is None else float(time_dilation_factor)
        if not math.isfinite(dilation) or not 0 < dilation <= 1:
            raise ValueError("time_dilation_factor must be in (0, 1]")
        constraint = None
        if constraint_pose is not None:
            constraint = torch.as_tensor(constraint_pose).detach().cpu()
            if constraint.shape != (6,) or not torch.isfinite(constraint).all():
                raise ValueError("constraint_pose must contain six finite pose-cost weights")
            constraint = constraint.tolist()
        if pre_dis is not None:
            pre_dis = float(pre_dis)
            if not math.isfinite(pre_dis):
                raise ValueError("pre_dis must be finite")
        request_id = str(uuid4())
        request = {
            "version": 1,
            "request_id": request_id,
            "op": "plan",
            "joint_names": self.active_joint_names,
            "qpos": qpos,
            "target_pose": target_ee_pose.rebase(root).tolist(),
            "world": self._world_payload(root),
            "dt": self.dt,
            "pre_dis": pre_dis,
            "constraint_pose": constraint,
            "time_dilation_factor": dilation,
        }
        serialized = json.dumps(request, allow_nan=False)
        max_size = 64 * 1024 * 1024
        if len(serialized.encode("utf-8")) > max_size:
            raise ValueError("CuRobo world request exceeds the 64 MiB websocket message limit")
        try:
            with connect(self.url, open_timeout=self.timeout, close_timeout=5, max_size=max_size) as websocket:
                websocket.send(serialized)
                response = json.loads(websocket.recv(timeout=self.timeout))
        except Exception as exc:
            raise RuntimeError(f"CuRobo websocket server unavailable at {self.url}: {exc}") from exc
        if not isinstance(response, dict):
            raise RuntimeError(f"Invalid CuRobo websocket response: {response!r}")
        if type(response.get("version")) is not int or response["version"] != 1:
            raise RuntimeError("CuRobo websocket protocol version mismatch")
        if response.get("request_id") != request_id:
            raise RuntimeError("CuRobo websocket response request_id mismatch")
        if type(response.get("ok")) is not bool:
            raise RuntimeError("Invalid CuRobo websocket response: ok must be a boolean")
        if not response["ok"]:
            raise RuntimeError(response.get("error", "CuRobo server rejected the request"))
        if type(response.get("success")) is not bool:
            raise RuntimeError("Invalid CuRobo websocket response: success must be a boolean")
        if not response["success"]:
            return RemotePlanResult(success=torch.tensor(False, device=self.task.device), interpolated_plan=None,
                                    status=response.get("status"))
        try:
            position = torch.as_tensor(response["position"], dtype=torch.float32)
            velocity = torch.as_tensor(response["velocity"], dtype=torch.float32)
        except (KeyError, TypeError, ValueError, RuntimeError) as exc:
            raise RuntimeError("Invalid CuRobo websocket trajectory") from exc
        if (
            position.ndim != 2 or position.shape[0] == 0 or position.shape[1] != 7
            or velocity.shape != position.shape
            or not torch.isfinite(position).all() or not torch.isfinite(velocity).all()
        ):
            raise RuntimeError("CuRobo trajectory must contain matching finite T x 7 position and velocity arrays")
        return RemotePlanResult(
            success=torch.tensor(True, device=self.task.device),
            interpolated_plan=_InterpolatedPlan(
                position=position.to(self.task.device), velocity=velocity.to(self.task.device)
            ),
        )

    def reset(self):
        self._mesh_cache.clear()
