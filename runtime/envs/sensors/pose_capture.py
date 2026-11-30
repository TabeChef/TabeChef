"""Xense sampling for native Newton states and recorded USD poses."""

import os
from types import SimpleNamespace

import numpy as np
from pxr import UsdGeom
import torch

from .xense import XenseTactileCfg, XenseTactileManager

IDENTITY_GEL = (0., 0., 0., 0., 0., 0., 1.)


class ReplayTarget:
    def __init__(self, vertices, faces):
        self.vertices = np.asarray(vertices,np.float32)
        self.faces = np.asarray(faces,np.int32)
        self.pose = None

    @classmethod
    def from_prim(cls, prim):
        if not prim or not prim.IsA(UsdGeom.Mesh):
            raise ValueError("The Xense target must be an authored mesh prim")
        mesh = UsdGeom.Mesh(prim)
        indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), np.int32)
        faces, offset = [], 0
        for count in mesh.GetFaceVertexCountsAttr().Get():
            faces.extend((indices[offset], indices[offset+i], indices[offset+i+1]) for i in range(1,count-1))
            offset += count
        return cls(mesh.GetPointsAttr().Get(),faces)

    def sensor_mesh(self):
        return self.vertices, self.faces

    def get_pose(self):
        return self

    def totensor(self, device):
        return torch.as_tensor(self.pose[[0,1,2,6,3,4,5]], dtype=torch.float32, device=device)


class ReplayScene(dict):
    env_prim_paths = ("/World",)


class XenseForPoses:
    """Use the same Coffee sensor adapter with native-Newton or USD gel poses."""

    def __init__(self, targets, actor, device="cpu"):
        os.environ.setdefault("EGL_PLATFORM","surfaceless")
        self.targets=targets
        self.actor=actor
        self.cfg=XenseTactileCfg(device=device,gel_offsets=(IDENTITY_GEL,IDENTITY_GEL),visualize=False,
                                 render_size=(120,210),target_actor=actor)
        self.pose_buffer=SimpleNamespace(torch=None)
        robot=SimpleNamespace(find_bodies=lambda names, preserve_order: ([0,1], names),
                              data=SimpleNamespace(body_pose_w=self.pose_buffer))
        task=SimpleNamespace(scene=ReplayScene(robot=robot),metadata={},
                             _actor_manager=SimpleNamespace(actors=targets))
        self.manager=XenseTactileManager(task,self.cfg)

    def sample(self, actor, target_pose, gel_poses):
        if actor!=self.actor:
            self.manager.set_target_actor(actor)
            self.manager.reset()
            self.actor=actor
        self.targets[actor].pose=target_pose
        self.pose_buffer.torch=torch.as_tensor(gel_poses[None],dtype=torch.float32,device=self.manager.device)
        return self.manager.update()


