"""Rigid and Newton tetrahedral actors sharing pose, point and mesh APIs."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
import torch
import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObject, RigidObjectCfg
from isaaclab.utils import configclass

from ..utils.transforms import Pose

if TYPE_CHECKING:
    from .._base_task import BaseTask


@configclass
class ActorCfg:
    name: str = "actor"
    object_cfg: AssetBaseCfg | RigidObjectCfg | None = None
    contact_points: list = []
    target_points: list = []
    functional_points: list = []
    orientation_points: list = []


class Actor:
    """Isaac Lab rigid object with UniVTAC-compatible pose helpers."""

    deformable = False
    static = False

    def __init__(
        self,
        task: "BaseTask",
        cfg: ActorCfg,
        object_instance: RigidObject | None = None,
    ):
        if cfg.object_cfg is None:
            raise ValueError(f"Actor {cfg.name!r} requires object_cfg")
        self.task = task
        self.cfg = cfg
        rot = cfg.object_cfg.init_state.rot
        self.init_pose = Pose(
            cfg.object_cfg.init_state.pos, (rot[3], rot[0], rot[1], rot[2])
        )
        self.object = object_instance
        if (
            not self.deformable
            and not self.static
            and self.object is None
            and getattr(task, "scene", None) is not None
        ):
            raise RuntimeError(
                "Actors must be declared in create_actors() before the scene is instantiated"
            )

    @classmethod
    def from_box(
        cls,
        task: "BaseTask",
        name: str,
        pose: Pose,
        size=(0.05, 0.05, 0.05),
        mass: float = 0.1,
    ) -> "Actor":
        object_cfg = RigidObjectCfg(
            prim_path=f"{{ENV_REGEX_NS}}/{name}",
            spawn=sim_utils.CuboidCfg(
                size=size,
                rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(),
                mass_props=sim_utils.MassCfg(mass=mass),
                collision_props=sim_utils.UsdPhysicsCollisionCfg(),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(
                pos=tuple(pose.p), rot=(pose.q[1], pose.q[2], pose.q[3], pose.q[0])
            ),
        )
        return cls(task, ActorCfg(name=name, object_cfg=object_cfg))

    @classmethod
    def from_usd_file(
        cls,
        task: "BaseTask",
        name: str,
        asset_path: str | Path,
        pose: Pose,
        density: float | None = None,
        *,
        mass: float | None = None,
    ) -> "Actor":
        from .assets import usd_cfg

        object_cfg = usd_cfg(
            name,
            asset_path,
            tuple(pose.p),
            quat=tuple(pose.q[[1, 2, 3, 0]]),
            density=density,
            mass=mass,
            collision=True,
        )
        return cls(task, ActorCfg(name=name, object_cfg=object_cfg))

    @property
    def points(self) -> dict[str, list]:
        return {
            "contact": self.cfg.contact_points,
            "target": self.cfg.target_points,
            "functional": self.cfg.functional_points,
            "orientation": self.cfg.orientation_points,
        }

    def get_pose(self, type="pose") -> Pose:
        if self.object is None:
            pose = self.init_pose.clone()
            return pose.to_transformation_matrix() if type == "matrix" else pose
        state = self.object.data.root_pose_w.torch[0]
        state = state.detach().cpu()
        pose = Pose.from_list(torch.cat((state[:3], state[6:7], state[3:6])))
        return pose.to_transformation_matrix() if type == "matrix" else pose

    def set_pose(self, pose: Pose) -> None:
        if self.object is None:
            self.init_pose = pose.clone()
            self.cfg.object_cfg.init_state.pos = tuple(pose.p)
            self.cfg.object_cfg.init_state.rot = (
                pose.q[1],
                pose.q[2],
                pose.q[3],
                pose.q[0],
            )
            return
        device = self.task.device
        values = pose.totensor(device=device)
        root_pose = torch.cat((values[:3], values[4:], values[3:4])).unsqueeze(0)
        self.object.write_root_pose_to_sim_index(root_pose=root_pose)
        self.object.write_root_velocity_to_sim_index(
            root_velocity=torch.zeros((1, 6), device=device)
        )

    def get_point(
        self,
        point_type: Literal["contact", "target", "functional", "orientation"],
        index: int,
        ret: Literal["pose", "matrix"] = "pose",
    ) -> Pose:
        points = self.points[point_type]
        if index >= len(points):
            raise IndexError(f"Index {index} out of range for {point_type} points")
        matrix = self.get_pose().to_transformation_matrix() @ np.asarray(points[index])
        return Pose.from_matrix(matrix) if ret == "pose" else matrix

    def iter_point(
        self, point_type: Literal["contact", "target", "functional", "orientation"]
    ):
        for index in range(len(self.points[point_type])):
            yield self.get_point(point_type, index)

    def register_point(
        self,
        pose: Pose,
        type: Literal["contact", "target", "functional", "orientation"] | None = None,
        point_type: (
            Literal["contact", "target", "functional", "orientation"] | None
        ) = None,
    ) -> int:
        type = type or point_type
        if type is None:
            raise ValueError("register_point requires type or point_type")
        local = (
            np.linalg.inv(self.get_pose().to_transformation_matrix())
            @ pose.to_transformation_matrix()
        )
        self.points[type].append(local)
        return len(self.points[type]) - 1

    def reset(self) -> None:
        self.set_pose(self.init_pose)

    def _geometry(self, purpose):
        from .geometry import extract_geometry

        return extract_geometry(self._usd_prim(), purpose=purpose)

    def collision_mesh(self):
        return self._geometry("collision")

    def _usd_prim(self):
        """Resolve the configured rigid body, including nested scene assets."""
        scene = self.task.scene
        env = scene.env_prim_paths[0]
        path = self.cfg.object_cfg.prim_path.replace('{ENV_REGEX_NS}', env)
        path = path.replace(getattr(scene, 'env_regex_ns', '/World/envs/env_.*'), env)
        prim = scene.stage.GetPrimAtPath(path)
        if not prim or not prim.IsValid():
            raise ValueError(f'Actor {self.cfg.name!r} has no USD prim at {path}')
        return prim

    def sensor_mesh(self):
        return self._geometry("sensor")


class StaticActor(Actor):
    """A fixed scene collider exposed through the same pose/mesh/point API."""

    static = True

    def set_pose(self, pose):
        if not np.allclose(
            pose.to_transformation_matrix(),
            self.init_pose.to_transformation_matrix(),
            atol=1e-6,
        ):
            raise ValueError("Configure fixed collider poses before creating the scene")


class ActorManager:
    def __init__(self, task: "BaseTask"):
        self.task = task
        self.actors: dict[str, Actor] = {}
        self.articulations = {}

    def add_from_box(
        self, name: str, pose: Pose, size=(0.05, 0.05, 0.05), mass: float = 0.1
    ) -> Actor:
        actor = Actor.from_box(self.task, name, pose, size=size, mass=mass)
        self.actors[name] = actor
        return actor

    def add_from_usd_file(
        self, name: str, asset_path: str, pose: Pose,
        density: float | None = None, *, mass: float | None = None,
    ) -> Actor:
        actor = Actor.from_usd_file(self.task, name, asset_path, pose, density=density, mass=mass)
        self.actors[name] = actor
        return actor

    def add_articulated(self, name, asset_dir):
        from .articulation_actor import ArticulatedActor

        if name in self.articulations:
            raise ValueError(f"Articulation already registered: {name}")
        actor = ArticulatedActor(self.task, name, asset_dir)
        self.articulations[name] = actor
        return actor

    def get_observations(self) -> dict[str, torch.Tensor]:
        return {
            name: actor.get_pose().totensor(device=self.task.device)
            for name, actor in self.actors.items()
        }

    def reset(self) -> None:
        for actor in self.actors.values():
            actor.reset()

    def add_soft_actor(self, actor: SoftActor) -> SoftActor:
        from .soft_actor import SoftActor

        if not isinstance(actor, SoftActor) or actor.task is not self.task:
            raise ValueError("Register a SoftActor belonging to this task")
        if actor.cfg.name in self.actors:
            raise ValueError(f"Actor already registered: {actor.cfg.name}")
        self.actors[actor.cfg.name] = actor
        return actor

    def update_visuals(self) -> None:
        from .soft_actor import SoftActor

        for actor in self.actors.values():
            if isinstance(actor, SoftActor):
                actor.update_visual()
