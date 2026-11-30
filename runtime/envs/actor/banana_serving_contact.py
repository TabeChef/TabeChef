"""Static friction feasibility for free MPM fruit resting in the serving bowl."""

import numpy as np
from scipy.optimize import nnls
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .banana_mpm import MASS, SPACING


def _cone(normal, friction):
    seed = np.eye(3)[np.argmin(abs(normal))]
    tangent = np.cross(normal, seed)
    tangent /= np.linalg.norm(tangent)
    other = np.cross(normal, tangent)
    return np.array([normal + friction * t for t in (tangent, -tangent, other, -other)]).T


def settle_bowl_contacts(pieces, bowl_pose, dt):
    """Stick only when active contacts can supply gravity and the stopping wrench."""
    if not pieces or any(p.pad_loads.any() for p in pieces):
        return False
    rot = Rotation.from_quat(bowl_pose[3:]).as_matrix()
    rim = bowl_pose[:3] + 0.085 * rot[:, 2]
    clouds, centers, previous, wants = [], [], [], []
    forces = []
    for i, p in enumerate(pieces):
        q = p.state.particle_q.numpy().astype(float)
        old = p.other.particle_q.numpy().astype(float)
        center = q.mean(0)
        local = q - center
        change = (q - old) / dt
        if np.linalg.norm(change, axis=1).max() > 0.045:
            return False
        mass = MASS * len(q)
        wants.append(
            np.r_[
                mass * (np.array([0.0, 0.0, 9.81]) - change.mean(0) / dt),
                -MASS * np.cross(local, change).sum(0) / dt / 0.05,
            ]
        )
        clouds.append(q)
        centers.append(center)
        previous.append(old)
        rel = q - rim
        radius = np.linalg.norm(rel, axis=1)
        contact = (rel @ rot[:, 2] <= 0) & (abs(radius - (0.080 - SPACING / 2)) < SPACING)
        candidates = np.flatnonzero(contact)
        if len(candidates):
            # The support band corresponds to one MPM particle layer. Keep
            # the deepest sample in each occupied patch of the bowl surface.
            cells = np.floor((q[candidates] - center) / (0.006)).astype(int)
            order = np.argsort(-radius[candidates])
            _, indices = np.unique(cells[order], axis=0, return_index=True)
            for k in candidates[order[indices]]:
                forces.append((i, None, q[k], -rel[k] / radius[k], 0.5))
    for i, a in enumerate(clouds):
        for j in range(i + 1, len(clouds)):
            b = clouds[j]
            if np.any(a.min(0) > b.max(0) + 2 * SPACING) or np.any(b.min(0) > a.max(0) + 2 * SPACING):
                continue
            distance, indices = cKDTree(b).query(a)
            touching = np.flatnonzero((distance > 1.0e-7) & (distance < 2 * SPACING))
            if not len(touching):
                continue
            cell = np.floor((a[touching] - centers[i]) / 0.009).astype(int)
            order = np.argsort(distance[touching])
            _, selected = np.unique(cell[order], axis=0, return_index=True)
            for k in touching[order[selected]]:
                arm = a[k] - b[indices[k]]
                forces.append((i, j, 0.5 * (a[k] + b[indices[k]]), arm / distance[k], 0.45))
    if not forces:
        return False
    # Each column is one nonnegative compressive contact force. A shared
    # fruit contact contributes equal and opposite force and torque.
    matrix = np.zeros((6 * len(pieces), 4 * len(forces)))
    for col, (i, j, point, normal, mu) in enumerate(forces):
        directions = _cone(normal, mu)
        columns = slice(4 * col, 4 * col + 4)
        for member, sign in ((i, 1.0), (j, -1.0)):
            if member is not None:
                torque = np.cross(point - centers[member], directions.T).T
                matrix[6 * member : 6 * member + 6, columns] = sign * np.vstack((directions, torque / 0.05))
    rhs = np.concatenate(wants)
    try:
        weights, residual = nnls(matrix, rhs, maxiter=3 * matrix.shape[1])
    except RuntimeError:
        return False
    if residual > 0.005 * np.linalg.norm(rhs):
        return False
    for p, q, old, center in zip(pieces, clouds, previous, centers):
        # Cancel only rigid modes after solving the contact wrench. Free
        # deformation remains; a later impact or moving collider wakes it.
        centered = q - center
        u, _, vt = np.linalg.svd(centered.T @ (old - old.mean(0)))
        u[:, -1] *= np.linalg.det(u @ vt)
        p.state.particle_q.assign((centered @ (u @ vt) + old.mean(0)).astype(np.float32))
        v = p.state.particle_qd.numpy()
        moment = centered.T @ centered
        omega = np.linalg.solve(np.trace(moment) * np.eye(3) - moment, np.cross(centered, v).sum(0))
        p.state.particle_qd.assign((v - v.mean(0) - np.cross(omega, centered)).astype(np.float32))
    for n, (i, j, point, normal, mu) in enumerate(forces):
        if j is None:
            pieces[i].bowl_normal_impulse += float(weights[4 * n : 4 * n + 4].sum() * dt * normal[2])
    return True
