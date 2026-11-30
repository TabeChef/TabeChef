"""Prepared articulated assets with live, link-bound contact targets."""

from dataclasses import dataclass, replace
from pathlib import Path
import hashlib
import json
import numpy as np
import torch
from isaaclab.assets import ArticulationCfg
import isaaclab.sim as sim_utils
from .actor import Actor, ActorCfg
from ..utils.transforms import Pose
from .annotations import read_annotations
from .assets import load_asset, asset_properties


@dataclass(frozen=True)
class ContactTarget:
    actor: Actor
    local_pose: Pose
    properties: dict
    offset_world: tuple = (0.0, 0.0, 0.0)

    def get_pose(self):
        pose = Pose.from_matrix(
            self.actor.get_pose(type="matrix")
            @ self.local_pose.to_transformation_matrix()
        )
        return pose.add_bias(self.offset_world, coord="world")

    def offset(self, value):
        return replace(self, offset_world=tuple(np.asarray(self.offset_world) + value))

    @property
    def sensor_side(self):
        return self.properties.get("contact_side", 0)

    @property
    def clearance(self):
        return self.properties.get("precontact_distance_m", 0.025)


class LinkActor(Actor):
    def __init__(self, task, name, articulation, cfg, body, mesh):
        super().__init__(
            task, ActorCfg(name=name, object_cfg=cfg), object_instance=articulation
        )
        self.body_name = body
        self.mesh = mesh
        self.body_index = None

    def get_pose(self, type="pose"):
        if self.body_index is None:
            self.body_index = self.object.find_bodies(self.body_name)[0][0]
        raw = self.object.data.body_link_pose_w.torch[0, self.body_index].detach().cpu()
        pose = Pose.from_list(torch.cat((raw[:3], raw[6:7], raw[3:6])))
        return pose.to_transformation_matrix() if type == "matrix" else pose

    def set_pose(self, pose):
        raise RuntimeError(
            "Reset the owning articulation; individual links cannot teleport"
        )

    def reset(self):
        pass

    def collision_mesh(self):
        return self.mesh

    def sensor_mesh(self):
        return self.mesh


class ArticulatedActor:
    """One articulation owner; each link is a normal Actor for sensing/planning."""

    def __init__(self, task, name, asset_dir):
        self.task = task
        self.name = name
        self.asset_dir = Path(asset_dir)
        self.landmarks, self.meshes = load_asset(self.asset_dir)
        self.source_path = Path(self.landmarks["source"])
        self.object = task.scene.articulations[name]
        self.links = {}
        self.targets = {}
        for role, part in self.landmarks["parts"].items():
            body = part["path"].rsplit("/", 1)[-1]
            actor = LinkActor(
                task,
                name + "_" + role,
                self.object,
                getattr(task.cfg.scene, name),
                body,
                self.meshes[role],
            )
            self.links[role] = actor
            task._actor_manager.actors[actor.cfg.name] = actor

    @staticmethod
    def scene_cfg(asset_dir, opening_deg=3.0, fixed=True):
        asset_dir = Path(asset_dir)
        if not fixed:
            raise ValueError("This packaged container has an authored fixed base")
        info = asset_properties(asset_dir)
        root = info["parts"]["base"]["path"].split("/")[-2]
        joint = info["joint_path"].rsplit("/", 1)[-1]
        return ArticulationCfg(
            prim_path="{ENV_REGEX_NS}/Box",
            spawn=sim_utils.UsdFileCfg(usd_path=str(asset_dir / "object.usd")),
            articulation_root_prim_path="/" + root,
            init_state=ArticulationCfg.InitialStateCfg(
                pos=tuple(info["initial_state"]["position"]),
                rot=tuple(info["initial_state"]["rotation_xyzw"]),
                joint_pos={joint: np.deg2rad(info["closed_joint_deg"] + opening_deg)},
                joint_vel={".*": 0},
            ),
            actuators={},
        )

    def reset(self):
        obj = self.object
        device = self.task.device
        obj.write_root_pose_to_sim_index(
            root_pose=obj.data.default_root_state.torch[:, :7].clone()
        )
        obj.write_root_velocity_to_sim_index(
            root_velocity=torch.zeros((1, 6), device=device)
        )
        obj.write_joint_position_to_sim_index(
            position=obj.data.default_joint_pos.torch.clone()
        )
        obj.write_joint_velocity_to_sim_index(
            velocity=torch.zeros_like(obj.data.default_joint_pos.torch)
        )
        self.task.sim.forward()
        self.task.scene.update(self.task.cfg.sim.dt)

    def load_annotations(self, path):
        entries = read_annotations(
            path,
            self.landmarks["asset_id"],
            self.landmarks["sha256"],
            asset_aliases=self.landmarks.get("annotation_asset_aliases", ()),
        )
        for entry in entries:
            matches = [
                actor
                for role, actor in self.links.items()
                if actor.body_name == entry["link_name"]
                and entry.get(
                    "link_path",
                    self.landmarks["parts"][role]["path"].removeprefix("/World/"),
                )
                == self.landmarks["parts"][role]["path"].removeprefix("/World/")
            ]
            if len(matches) != 1:
                raise ValueError(
                    f"Unknown/ambiguous annotation link: {entry['link_name']}"
                )
            self.targets[entry["name"]] = ContactTarget(
                matches[0], Pose.from_matrix(np.asarray(entry["gel_pose_link"])), entry
            )
        return self.targets

    def point(self, name):
        return self.targets[name]

    def angle_deg(self):
        return (
            float(torch.rad2deg(self.object.data.joint_pos.torch[0, 0]).item())
            - self.landmarks["closed_joint_deg"]
        )

    def pose_at_angle(self, opening):
        from scipy.spatial.transform import Rotation

        base = self.links["base"].get_pose()
        r = Rotation.from_rotvec(
            np.asarray(self.landmarks["joint_axis_asset"])
            * np.deg2rad(self.landmarks["closed_joint_deg"] + opening)
        ).as_matrix()
        h = np.asarray(self.landmarks["hinge_asset_m"])
        m = np.eye(4)
        m[:3, :3] = r
        m[:3, 3] = h - r @ h
        return Pose.from_matrix(base.to_transformation_matrix() @ m)
