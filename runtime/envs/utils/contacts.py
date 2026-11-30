"""Shared Newton contact observations; candidate geometry is not solved force."""

from dataclasses import dataclass
from fnmatch import fnmatch
import numpy as np
from scipy.spatial.transform import Rotation


def contact_point_world(point, body_index, body_poses):
    """Newton contact points on static shapes are already in world space."""
    if body_index < 0:
        return np.asarray(point)
    pose = body_poses[body_index]
    return Rotation.from_quat(pose[3:]).apply(point) + pose[:3]


@dataclass
class ContactMonitorCfg:
    sensor_shapes: str = "*/XenseWS/Collision/*"
    target_shapes: str = "*"
    max_penetration_m: float = 0.006
    force_threshold_n: float = 0.001


class ContactMonitor:
    def __init__(self, task, cfg):
        self.task, self.cfg = task, cfg
        self.reset()

    def reset(self):
        self._solved_step = -1
        self._pairs = []
        self._force_by_pair = {}
        self.max_penetration = 0.0

    def pairs(self):
        from isaaclab_newton.physics import NewtonManager
        import newton

        if self._solved_step == self.task.step_count:
            return self._pairs
        model = NewtonManager.get_model()
        solver = NewtonManager._solver
        solved_state=NewtonManager.get_state_0()
        if hasattr(solver,'solver') and hasattr(solver,'entry_state'):
            coupled=solver
            solver=coupled.solver('robot')
            model=solver.model
            solved_state=coupled.entry_state('robot','output')
        if not hasattr(self, "_force_contacts"):
            self._force_contacts = newton.Contacts(
                solver.get_max_contact_count(),
                0,
                device=model.device,
                requested_attributes={"force"},
            )
        solver.update_contacts(self._force_contacts, solved_state)
        c = self._force_contacts
        n = int(c.rigid_contact_count.numpy()[0])
        forces = c.force.numpy()[:n, :3]
        if not np.isfinite(forces).all():
            raise RuntimeError("Non-finite solved contact force")
        ids = np.flatnonzero(
            np.linalg.norm(forces, axis=1) > self.cfg.force_threshold_n
        )
        a = c.rigid_contact_shape0.numpy()
        b = c.rigid_contact_shape1.numpy()
        self._force_by_pair = {}
        for i in ids:
            pair = (model.shape_label[a[i]], model.shape_label[b[i]])
            self._force_by_pair[pair] = self._force_by_pair.get(pair, 0.) + float(np.linalg.norm(forces[i]))
        self._pairs = sorted(self._force_by_pair)
        self._solved_step = self.task.step_count
        return self._pairs

    def loaded(self, body, target):
        return any(
            any(body in x for x in pair) and any(target in x for x in pair)
            for pair in self.pairs()
        )

    def force_norm(self, body, target):
        """Sum solved contact-force magnitudes for the selected shape pairs (N)."""
        self.pairs()
        return sum(force for pair, force in self._force_by_pair.items()
            if any(body in x for x in pair) and any(target in x for x in pair))

    def update(self):
        if self.task.step_count % 4:
            return
        from isaaclab_newton.physics import NewtonManager

        m = NewtonManager.get_model()
        c = NewtonManager.get_contacts()
        n = int(c.rigid_contact_count.numpy()[0])
        a = c.rigid_contact_shape0.numpy()[:n]
        b = c.rigid_contact_shape1.numpy()[:n]
        candidates = []
        for i, (x, y) in enumerate(zip(a, b)):
            names = (m.shape_label[x], m.shape_label[y])
            if (
                fnmatch(names[0], self.cfg.sensor_shapes)
                and fnmatch(names[1], self.cfg.target_shapes)
            ) or (
                fnmatch(names[1], self.cfg.sensor_shapes)
                and fnmatch(names[0], self.cfg.target_shapes)
            ):
                candidates.append(i)
        if not candidates:
            return
        poses = NewtonManager.get_state_0().body_q.numpy()
        bodies = m.shape_body.numpy()
        p0 = c.rigid_contact_point0.numpy()
        p1 = c.rigid_contact_point1.numpy()
        normals = c.rigid_contact_normal.numpy()
        for i in candidates:
            world = []
            for shape, p in [(a[i], p0[i]), (b[i], p1[i])]:
                world.append(contact_point_world(p, bodies[shape], poses))
            depth = max(0.0, -float(np.dot(world[1] - world[0], normals[i])))
            self.max_penetration = max(self.max_penetration, depth)
            if depth > self.cfg.max_penetration_m:
                self.task.metadata["penetration_failure"] = dict(
                    depth_m=depth, shapes=[m.shape_label[a[i]], m.shape_label[b[i]]],
                    step=self.task.step_count)
                self.task.metadata["failure"] = (
                    f"Physical penetration {depth*1000:.2f} mm exceeded limit"
                )
                raise RuntimeError(self.task.metadata["failure"])
