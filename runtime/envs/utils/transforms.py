"""Pure geometry helpers used by migrated UniVTAC tasks.

Uses Isaac's scalar-first ``wxyz`` quaternion convention and has no Isaac/TacEx
runtime dependency, so it is safe to import from planners and unit tests.
"""
from __future__ import annotations
from typing import Literal
import numpy as np
import torch
from scipy.spatial.transform import Rotation


def _quat_to_xyzw(q):
    q = np.asarray(q, dtype=float).reshape(4)
    return np.asarray([q[1], q[2], q[3], q[0]], dtype=float)


def _quat_from_xyzw(q):
    q = np.asarray(q, dtype=float).reshape(4)
    return np.asarray([q[3], q[0], q[1], q[2]], dtype=float)


class Pose:
    """Position plus scalar-first quaternion pose.

    ``add_rotation`` intentionally follows UniVTAC: a local Euler rotation is
    left-multiplied and keeps this pose's position fixed.  This differs from a
    body-frame/right-multiply convention and is relied on by task actions.
    """
    def __init__(self, p=(0., 0., 0.), q=(1., 0., 0., 0.)):
        self.p = np.asarray(p, dtype=float).reshape(3).copy()
        self.q = np.asarray(q, dtype=float).reshape(4).copy()
        n = np.linalg.norm(self.q)
        self.q = self.q / n if n > 1e-8 else np.array([1., 0., 0., 0.])

    @classmethod
    def from_list(cls, value):
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu().tolist()
        elif isinstance(value, np.ndarray):
            value = value.tolist()
        value = list(value)
        if len(value) not in (3, 7):
            raise ValueError(f"Pose expects 3 or 7 values, got {len(value)}")
        return cls(value[:3], value[3:] if len(value) == 7 else (1, 0, 0, 0))

    @classmethod
    def from_matrix(cls, matrix):
        matrix = np.asarray(matrix, dtype=float)
        if matrix.shape != (4, 4):
            raise ValueError(f"Expected a 4x4 matrix, got {matrix.shape}")
        return cls(matrix[:3, 3], _quat_from_xyzw(Rotation.from_matrix(matrix[:3, :3]).as_quat()))

    @property
    def R(self):
        return Rotation.from_quat(_quat_to_xyzw(self.q)).as_matrix()

    @property
    def euler(self):
        return Rotation.from_quat(_quat_to_xyzw(self.q)).as_euler("xyz")

    def clone(self):
        return Pose(self.p, self.q)

    def __eq__(self, other):
        return isinstance(other, Pose) and np.allclose(self.p, other.p) and (np.allclose(self.q, other.q) or np.allclose(self.q, -other.q))

    def __getitem__(self, key):
        return np.concatenate((self.p, self.q))[key]

    def __setitem__(self, key, value):
        data = np.concatenate((self.p, self.q)); data[key] = value
        self.p, self.q = data[:3].copy(), data[3:].copy()
        n = np.linalg.norm(self.q)
        if n > 1e-8: self.q /= n

    def __repr__(self):
        return f"Pose(p={self.p.tolist()}, q={self.q.tolist()})"

    def __str__(self):
        return "Pose(" + ", ".join(f"{x:.3f}" for x in self.tolist()) + ")"

    def __add__(self, other):
        return self.add_offset(other if isinstance(other, Pose) else Pose.from_list(other))

    def tolist(self):
        return np.concatenate((self.p, self.q)).tolist()

    def totensor(self, *, device="cpu", dtype=torch.float32):
        return torch.tensor(self.tolist(), device=device, dtype=dtype)

    def to_transformation_matrix(self):
        matrix = np.eye(4); matrix[:3, :3] = self.R; matrix[:3, 3] = self.p
        return matrix

    def inv(self):
        return Pose.from_matrix(np.linalg.inv(self.to_transformation_matrix()))

    def add_bias(self, vector, coord: Literal["world", "local"] | "Pose" = "local", clone=True):
        vector = np.asarray(vector, dtype=float).reshape(3)
        if isinstance(coord, Pose): vector = coord.R @ vector
        elif coord == "local": vector = self.R @ vector
        elif coord != "world": raise ValueError(f"Unknown coordinate frame: {coord!r}")
        if clone: return Pose(self.p + vector, self.q)
        self.p += vector; return self

    def add_rotation(self, euler, coord: Literal["world", "local"] | "Pose" = "local", clone=True):
        """Left multiply rotation; local keeps position, world rotates about origin."""
        delta = Rotation.from_euler("xyz", np.asarray(euler, dtype=float).reshape(3))
        if isinstance(coord, Pose):
            relative = self.rebase(to_coord=coord)
            rot = delta * Rotation.from_quat(_quat_to_xyzw(relative.q))
            rel_pose = Pose(delta.apply(relative.p), _quat_from_xyzw(rot.as_quat()))
            result = Pose.from_matrix(coord.to_transformation_matrix() @ rel_pose.to_transformation_matrix())
        else:
            if coord not in ("local", "world"): raise ValueError(f"Unknown coordinate frame: {coord!r}")
            rot = delta * Rotation.from_quat(_quat_to_xyzw(self.q))
            position = delta.apply(self.p) if coord == "world" else self.p.copy()
            result = Pose(position, _quat_from_xyzw(rot.as_quat()))
        if clone: return result
        self.p, self.q = result.p, result.q; return self

    def add_offset(self, other, coord: Literal["world", "local"] = "local", clone=True):
        """Apply UniVTAC's local offset (position in self frame, orientation left multiplied)."""
        other = other if isinstance(other, Pose) else Pose.from_list(other)
        if coord == "local": position = self.p + self.R @ other.p
        elif coord == "world": position = self.p + other.p
        else: raise ValueError(f"Unknown coordinate frame: {coord!r}")
        rot = Rotation.from_quat(_quat_to_xyzw(other.q)) * Rotation.from_quat(_quat_to_xyzw(self.q))
        result = Pose(position, _quat_from_xyzw(rot.as_quat()))
        if clone: return result
        self.p, self.q = result.p, result.q; return self

    def rebase(self, to_coord: Literal["world"] | "Pose" = "world", from_coord: Literal["world"] | "Pose" = "world", clone=True):
        transform = self.to_transformation_matrix()
        if isinstance(from_coord, Pose): transform = from_coord.to_transformation_matrix() @ transform
        if isinstance(to_coord, Pose): transform = np.linalg.inv(to_coord.to_transformation_matrix()) @ transform
        result = Pose.from_matrix(transform)
        if clone: return result
        self.p, self.q = result.p, result.q; return self

    @staticmethod
    def create_noise(vec=(0., 0., 0.), euler=(0., 0., 0.), rng=None):
        rng = np.random.default_rng() if rng is None else rng
        def sample(values):
            return [rng.uniform(v[0], v[1]) if isinstance(v, (list, tuple, np.ndarray)) else rng.uniform(-v, v) for v in values]
        return Pose(sample(vec), _quat_from_xyzw(Rotation.from_euler("xyz", sample(euler)).as_quat()))


def estimate_rigid_transform(points_a, points_b):
    """Return homogeneous transform mapping column points ``a`` to ``b``."""
    points_a, points_b = np.asarray(points_a, dtype=float), np.asarray(points_b, dtype=float)
    if points_a.shape != points_b.shape or points_a.ndim != 2 or points_a.shape[1] != 3 or len(points_a) < 3:
        raise ValueError("points_a and points_b must have shape (N, 3), N >= 3")
    ca, cb = points_a - points_a.mean(0), points_b - points_b.mean(0)
    u, _, vt = np.linalg.svd(ca.T @ cb); rotation = u @ vt
    if np.linalg.det(rotation) < 0: u[:, -1] *= -1; rotation = u @ vt
    matrix = np.eye(4); matrix[:3, :3] = rotation.T; matrix[:3, 3] = points_b.mean(0) - points_a.mean(0) @ rotation
    return matrix


def rotate_cone(new_pt, origin, z_dir=np.array([0., 0., 1.])):
    x = np.asarray(origin, float).reshape(3) - np.asarray(new_pt, float).reshape(3); x /= max(np.linalg.norm(x), 1e-12)
    base = np.asarray(z_dir, float).reshape(3); z = base - np.dot(x, base) * x
    if np.linalg.norm(z) < 1e-8:
        base = np.array([1., 0., 0.]) if abs(x[0]) < .9 else np.array([0., 1., 0.]); z = base - np.dot(x, base) * x
    z /= np.linalg.norm(z); y = np.cross(z, x); return np.stack([x, y, z], axis=1)


def rotate_along_axis(target_pose, center_pose, axis, theta=np.pi/2, axis_type="center", towards=None, camera_face=None):
    if theta == 0: return target_pose.tolist()
    axis = np.asarray(axis, float).reshape(3)
    if axis_type == "center": world_axis = center_pose.R @ axis
    elif axis_type == "target": world_axis = target_pose.R @ axis
    elif axis_type == "world": world_axis = axis
    else: raise ValueError(f"Unknown axis_type: {axis_type!r}")
    world_axis /= max(np.linalg.norm(world_axis), 1e-12); rotation = Rotation.from_rotvec(world_axis * theta)
    position = rotation.apply(target_pose.p - center_pose.p) + center_pose.p
    if towards is not None and np.dot(position - center_pose.p, np.asarray(towards, float).reshape(3)) < 0:
        rotation = Rotation.from_rotvec(-world_axis * theta); position = rotation.apply(target_pose.p - center_pose.p) + center_pose.p
    orientation = Rotation.from_matrix(rotate_cone(position, center_pose.p, camera_face)) if camera_face is not None else rotation * Rotation.from_quat(_quat_to_xyzw(target_pose.q))
    return Pose(position, _quat_from_xyzw(orientation.as_quat())).tolist()


def rotate2rob(target_pose, rob_pose, box_pose, theta=.5):
    v1, v2 = target_pose.R[:, 0], box_pose.p - rob_pose.p; v2 /= max(np.linalg.norm(v2), 1e-12)
    axis = np.cross(v1, v2); norm = np.linalg.norm(axis)
    if norm < 1e-10: return target_pose.tolist()
    angle = np.arccos(np.clip(np.dot(v1, v2), -1., 1.)); return rotate_along_axis(target_pose, box_pose, axis, theta=angle*theta, axis_type="world", towards=-v2)


def choose_dirct(block_mat, base_pose):
    block_mat = np.asarray(block_mat, float); points = block_mat[:3, :3] @ np.array([[1,-1,0,0],[0,0,1,-1],[0,0,0,0]])
    return points[:, np.argmin(np.sum((points - base_pose.p.reshape(3,1)) ** 2, axis=0))] + block_mat[:3,3]


def cal_quat_dis(quat1, quat2):
    q1, q2 = np.asarray(quat1,float).reshape(4), np.asarray(quat2,float).reshape(4); q1 /= max(np.linalg.norm(q1),1e-12); q2 /= max(np.linalg.norm(q2),1e-12)
    return float(2*np.arccos(np.clip(abs(np.dot(q1,q2)),-1.,1.))/np.pi)


def get_align_matrix(v1, v2):
    v1, v2 = np.asarray(v1,float).reshape(3), np.asarray(v2,float).reshape(3); v1 /= max(np.linalg.norm(v1),1e-12); v2 /= max(np.linalg.norm(v2),1e-12)
    cross, dot = np.cross(v1,v2), np.clip(np.dot(v1,v2),-1.,1.)
    if np.linalg.norm(cross) < 1e-8:
        if dot > 0: return np.eye(3)
        axis = np.array([1.,0.,0.]) if abs(v1[0]) < .9 else np.array([0.,1.,0.]); axis -= axis.dot(v1)*v1; axis /= np.linalg.norm(axis)
        return Rotation.from_rotvec(np.pi*axis).as_matrix()
    return Rotation.from_rotvec(cross/np.linalg.norm(cross)*np.arccos(dot)).as_matrix()


def generate_rotate_vectors(axis, angle, base=None, vector=np.array([1.,0.,0.])):
    base_m = np.eye(4) if base is None else base.to_transformation_matrix()
    if isinstance(axis,str):
        axis = {"x":[1,0,0],"y":[0,1,0],"z":[0,0,1]}.get(axis)
        if axis is None: raise ValueError("axis must be x, y or z")
    axis = base_m[:3,:3] @ np.asarray(axis,float).reshape(3); vector = base_m[:3,:3] @ np.asarray(vector,float).reshape(3); axis /= max(np.linalg.norm(axis),1e-12)
    return np.column_stack([Rotation.from_rotvec(axis*a).apply(vector) for a in np.asarray(angle,float).reshape(-1)])


def get_product_vector(v1, v2):
    v1 = np.asarray(v1,float).reshape(3); v1 /= max(np.linalg.norm(v1),1e-12); return np.dot(v1,np.asarray(v2,float).reshape(3))*v1


def get_place_pose(actor_pose, target_pose, constrain="free", align_axis=None, actor_axis=np.array([1.,0.,0.]), actor_axis_type="actor"):
    actor_m, target_m = actor_pose.to_transformation_matrix().copy(), target_pose.to_transformation_matrix(); actor_m[:3,3] = target_m[:3,3]
    tx, ty, tz = target_m[:3,0], target_m[:3,1], target_m[:3,2]; actor_m[:3,:3] = get_align_matrix(actor_m[:3,2],tz) @ actor_m[:3,:3]
    if constrain == "align":
        axes = target_m[:3,:3][:,:1] if align_axis is None else np.asarray(align_axis,float).reshape(3,-1); axes /= np.maximum(np.linalg.norm(axes,axis=0,keepdims=True),1e-12)
        local_axis = np.asarray(actor_axis,float).reshape(3); world_axis = actor_m[:3,:3]@local_axis if actor_axis_type == "actor" else local_axis; align = axes[:,np.argmax(world_axis@axes)]
        actor_xy = get_product_vector(tx,world_axis)+get_product_vector(ty,world_axis); align_xy = get_product_vector(tx,align)+get_product_vector(ty,align)
        if np.linalg.norm(actor_xy)>1e-8 and np.linalg.norm(align_xy)>1e-8: actor_m[:3,:3] = get_align_matrix(actor_xy,align_xy) @ actor_m[:3,:3]
    return Pose.from_matrix(actor_m)


def get_face_prod(q, local_axis, target_axis):
    return float(np.dot(Pose(q=q).R @ np.asarray(local_axis,float).reshape(3), np.asarray(target_axis,float).reshape(3)))


def construct_grasp_pose(p, grasp_from, camera_up):
    grasp_from, camera_up = np.asarray(grasp_from,float).reshape(3), np.asarray(camera_up,float).reshape(3); z = -grasp_from/max(np.linalg.norm(grasp_from),1e-12); x = camera_up/max(np.linalg.norm(camera_up),1e-12)
    return Pose(p, _quat_from_xyzw(Rotation.from_matrix(np.stack([x,np.cross(z,x),z],axis=1)).as_quat()))


def calculate_target_pose(real_pose, set_pose, relative_real_pose):
    return Pose.from_matrix(set_pose.to_transformation_matrix() @ np.linalg.inv(real_pose.to_transformation_matrix()) @ relative_real_pose.to_transformation_matrix())
