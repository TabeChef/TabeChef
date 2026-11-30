"""Elastic-plastic banana domains for full-depth planar cuts in Newton."""

import newton
import numpy as np
import warp as wp
from newton.solvers import SolverImplicitMPM
from scipy.spatial import ConvexHull, QhullError, cKDTree
from scipy.spatial.transform import Rotation

SPACING = 0.003
GRID_SPACING = 0.005
DT = 1 / 120
BLADE_HALF = np.array([0.0018, 0.055, 0.022])
MASS = 980 * SPACING**3
GEL_STIFFNESS_PER_AREA = 160_000.0 / 0.005  # Elastic modulus / pad thickness (N/m³).
STATE_FIELDS = (
    "particle_qd_grad",
    "particle_elastic_strain",
    "particle_Jp",
    "particle_stress",
    "particle_transform",
)


def banana():
    """Volume samples of a procedural tapered, curved, peeled fruit."""
    axis = np.arange(-0.096, 0.097, SPACING)
    x, y, z = np.meshgrid(
        axis, np.arange(-0.028, 0.061, SPACING), np.arange(SPACING / 2, 0.046, SPACING), indexing="ij"
    )
    t = x / 0.099
    radius = 0.019 * np.sqrt(1 - t * t)
    center_y = 0.041 * t * t
    inside = ((y - center_y) / radius) ** 2 + ((z - 0.020) / radius) ** 2 <= 1
    return np.column_stack((x[inside], y[inside], z[inside])).astype(np.float32)


# Native material resolves local indentation at the narrow cutting edge.
# Detached slices additionally resist sub-grid shear during broad-face contact.
FLESH_YOUNG_MODULUS_PA = 100_000.0
FLESH_YIELD_STRESS_PA = 16_000.0
FLESH_YIELD_PRESSURE_PA = 200_000.0
FIRM_SHAPE_FREQUENCY = 340.0
COHESIVE_ENERGY_PER_AREA = 3.0
LINK_FREQUENCY = 210.0


@wp.kernel
def _project_material_history(
    strain: wp.array(dtype=wp.mat33),
    gradient: wp.array(dtype=wp.mat33),
    stress: wp.array(dtype=wp.mat33),
    rotation: wp.mat33,
    spin: wp.mat33,
    fraction: float,
):
    # Keep the APIC affine velocity and elastic history consistent with the
    # corrected particle motion. Otherwise old grid strain can release spurious
    # energy many frames after a slice has already come to rest.
    i = wp.tid()
    strain[i] = (1.0 - fraction) * strain[i] + fraction * rotation
    gradient[i] = (1.0 - fraction) * gradient[i] + fraction * spin
    stress[i] = (1.0 - fraction) * stress[i]


class Piece:

    def __init__(
        self,
        ids,
        positions,
        velocities,
        device,
        blade_mesh=None,
        board_box=None,
        reference=None,
        pad_size=None,
        bowl_mesh=None,
    ):
        self.incising = False
        self.blade_side = 0
        self.detached_slice = False
        self.ids = ids
        self.reference = None if reference is None else np.asarray(reference, dtype=np.float64)
        if self.reference is not None:
            self.rest_centered = self.reference - self.reference.mean(axis=0)
        self.blade_friction = 0.25
        self.board_friction = 0.65
        self.board_box = board_box
        self.blade_mesh = blade_mesh
        builder = newton.ModelBuilder()
        SolverImplicitMPM.register_custom_attributes(builder)
        blade = builder.add_body(is_kinematic=True, label="blade")
        if blade_mesh is not None:
            builder.add_shape_mesh(body=blade, mesh=blade_mesh, cfg=builder.ShapeConfig(mu=self.blade_friction))
        else:
            builder.add_shape_box(
                body=blade,
                hx=BLADE_HALF[0],
                hy=BLADE_HALF[1],
                hz=BLADE_HALF[2],
                cfg=newton.ModelBuilder.ShapeConfig(mu=self.blade_friction),
            )
        self.pad_size = pad_size
        self.pad_depth = np.zeros(2)
        self.gel_shear_origins = np.full((2, len(ids), 2), np.nan) if pad_size is not None else None
        self.resting_bounds = None
        self.resting_steps = 0
        self.bowl_mesh = bowl_mesh
        if bowl_mesh is not None:
            bowl_body = builder.add_body(is_kinematic=True, label="serving_bowl")
            builder.add_shape_mesh(body=bowl_body, mesh=bowl_mesh, cfg=builder.ShapeConfig(mu=0.5))

        if board_box is None:
            builder.add_ground_plane(cfg=builder.ShapeConfig(mu=self.board_friction))
        else:
            center, half = board_box
            builder.add_shape_box(
                body=-1,
                xform=wp.transform(center, wp.quat_identity()),
                hx=half[0],
                hy=half[1],
                hz=half[2],
                cfg=builder.ShapeConfig(mu=self.board_friction),
            )
        builder.add_particles(
            pos=positions.tolist(),
            vel=velocities.tolist(),
            mass=[MASS] * len(ids),
            radius=[SPACING / 2] * len(ids),
        )
        self.model = builder.finalize(device=device)
        material = self.model.mpm
        material.young_modulus.fill_(FLESH_YOUNG_MODULUS_PA if reference is not None else 50_000.)
        material.poisson_ratio.fill_(0.32)
        material.yield_stress.fill_(FLESH_YIELD_STRESS_PA if reference is not None else 8_000.)
        material.yield_pressure.fill_(FLESH_YIELD_PRESSURE_PA if reference is not None else 100_000.)
        material.tensile_yield_ratio.fill_(1)
        self.state, self.other = self.model.state(), self.model.state()
        self.solver = SolverImplicitMPM(
            self.model,
            SolverImplicitMPM.Config(
                voxel_size=GRID_SPACING,
                max_iterations=80 if blade_mesh is not None else 45,
                tolerance=1.0e-8 if blade_mesh is not None else 1.0e-4,
                warmstart_mode="particles",
                collider_basis="Q1",
                collider_velocity_mode="forward",
            ),
        )
        self.solver.setup_collider(model=self.model)
        self.solver.reset(self.state)
        self.blade_ids = np.flatnonzero(self.solver.collider_body_index.numpy() == blade)
        self.bowl_ids = (
            np.flatnonzero(self.solver.collider_body_index.numpy() == bowl_body)
            if bowl_mesh is not None
            else np.empty(0, dtype=int)
        )
        self.bowl_normal_impulse = 0.0
        self.pad_loads = np.zeros(2)
        self.blade_impulse = np.zeros(3)
        if blade_mesh is not None:
            # The authored blade is thin along local Z. Convex inequalities
            # give its finite cross-section, including the taper at the tip.
            self.blade_planes = ConvexHull(blade_mesh.vertices).equations
            self.blade_bounds = np.stack((blade_mesh.vertices.min(axis=0), blade_mesh.vertices.max(axis=0)))
            self.blade_outline = ConvexHull(blade_mesh.vertices[:, :2]).equations
            self.blade_thickness_bounds = np.array([blade_mesh.vertices[:,2].min(), blade_mesh.vertices[:,2].max()])
            self.ccd_mesh = wp.Mesh(
                points=wp.array(blade_mesh.vertices, dtype=wp.vec3, device=device),
                indices=wp.array(blade_mesh.indices.flatten(), dtype=int, device=device),
                velocities=wp.zeros(len(blade_mesh.vertices), dtype=wp.vec3, device=device),
            )
            self.before_strain = wp.empty(len(ids), dtype=wp.vec3, device=device)
            self.ccd_end = wp.empty(1, dtype=wp.transform, device=device)
            self.ccd_counts = wp.zeros(2, dtype=int, device=device)

    def step(self, start, end):
        pose = np.r_[start, 0, 0, 0, 1].astype(np.float32)[None]
        speed = np.r_[(end - start) / DT, 0, 0, 0].astype(np.float32)[None]
        self.advance(pose, speed)

    def advance(self, pose, speed, end=None, dt=DT, bowl_motion=None):
        """Begin-of-tick collider transform (XYZ, XYZW) and world twist."""
        if self.pad_size is not None:
            self._gel_contact(pose[1:], speed[1:], dt)
        transforms, twists = pose[:1], speed[:1]
        if self.bowl_mesh is not None:
            transforms = np.vstack((transforms, bowl_motion[0])).astype(np.float32)
            twists = np.vstack((twists, bowl_motion[1])).astype(np.float32)
        for state in (self.state, self.other):
            state.body_q.assign(transforms)
            state.body_qd.assign(twists)
        if self.reference is not None and end is None and not (self.incising or self.detached_slice):
            self._elastic_velocity(dt)
        self.solver.step(self.state, self.other, None, None, dt)
        self.solver.project_outside(self.other, self.other, dt)
        if end is not None:
            self.ccd_end.assign(end[:1])
            self._sweep(self.state.particle_q, self.state.body_q, dt)
            # Use the same constitutive stabilization before and during entry.
            # Switching it on at the first split snaps the loaded stem back
            # toward rest, even at the opposite end of the fruit.
            if self.reference is not None:
                self._limit_material_strain(dt, end[0])
            if self.blade_side:
                self._resolve_cut_side(end[0], speed[0])
        self.state, self.other = self.other, self.state
        impulses, _, indices = self.solver.collect_collider_impulses(self.state)
        shape_ids, impulse = indices.numpy(), impulses.numpy()
        self.blade_impulse += impulse[np.isin(shape_ids, self.blade_ids)].sum(axis=0)
        if self.bowl_mesh is not None:
            self.bowl_normal_impulse = abs(impulse[np.isin(shape_ids, self.bowl_ids), 2].sum())
            self._resolve_bowl_lining(bowl_motion, dt)

    def _resolve_bowl_lining(self, motion, dt):
        """Enforce the serving bowl's inside surface below the grid spacing.

        The asset has concentric 80/85 mm hemispheres. The native solver takes
        the impact; project residual penetration of the stiff particle domain
        against the inner wall, including the half particle contact radius.
        """
        pose, twist = motion
        rot = Rotation.from_quat(pose[3:]).as_matrix()
        center = np.asarray(pose[:3]) + rot[:, 2] * 0.085
        q = self.state.particle_q.numpy().astype(float)
        local = (q - center) @ rot
        if np.linalg.norm(local.mean(0)[:2]) > 0.086 or np.min(local[:, 2]) > 0:
            return
        distance = np.linalg.norm(local, axis=1)
        radius = 0.080 - SPACING / 2
        # Only the interior face below the lip can support a served piece.
        contact = (local[:, 2] < 0.0) & (distance > radius) & (distance < 0.093)
        if not contact.any():
            return
        normals = -(local[contact] / distance[contact, None]) @ rot.T
        depth = distance[contact] - radius
        shift = np.zeros(3)
        for _ in range(8):
            gap = depth - normals @ shift
            deepest = np.argmax(gap)
            if gap[deepest] < 1.0e-6:
                break
            shift += gap[deepest] * normals[deepest]
        self.state.particle_q.assign((q + shift).astype(np.float32))
        # Transfer the unilateral support through the stiff domain. Applying
        # the reaction only to the bottom row leaves the center falling even
        # after its position has been projected out of the wall.
        velocity = self.state.particle_qd.numpy().astype(float)
        com = q.mean(0)
        offset = q - com
        mass = len(q) * MASS
        moment = MASS * (offset.T @ offset)
        inv_i = np.linalg.inv(np.trace(moment) * np.eye(3) - moment)
        linear = velocity.mean(0)
        angular = inv_i @ (MASS * np.cross(offset, velocity).sum(0))
        initial_v, initial_w = linear.copy(), angular.copy()
        surface = q[contact]
        quadrants = (surface[:, 0] > com[0]).astype(int) + 2 * (surface[:, 1] > com[1])
        for region in np.unique(quadrants):
            ids = quadrants == region
            location = np.average(surface[ids], axis=0, weights=depth[ids])
            normal = center - location
            normal /= np.linalg.norm(normal)
            arm = location - com
            skew = np.cross(arm, np.eye(3)).T
            response = np.eye(3) / mass - skew @ inv_i @ skew
            wall_v = np.asarray(twist[:3]) + np.cross(twist[3:], location - pose[:3])
            relative = linear + np.cross(angular, arm) - wall_v
            normal_impulse = max(0.0, -relative @ normal / (normal @ response @ normal))
            impulse = normal * normal_impulse
            relative += response @ impulse
            tangent = relative - (relative @ normal) * normal
            speed = np.linalg.norm(tangent)
            if speed > 1.0e-9:
                tangent /= speed
                impulse -= tangent * min(0.5 * normal_impulse, speed / (tangent @ response @ tangent))
            linear += impulse / mass
            angular += inv_i @ np.cross(arm, impulse)
            self.bowl_normal_impulse += max(0.0, impulse[2])
        velocity += linear - initial_v + np.cross(angular - initial_w, offset)
        self.state.particle_qd.assign(velocity.astype(np.float32))

    def advance_on_board(self, pose, speed, end, dt, bowl_motion, allow_sleep):
        """A settled island wakes before any swept collider reaches its AABB."""
        if allow_sleep and self.resting_bounds is not None:
            lo, hi = self.resting_bounds
            # Test the oriented blade at both ends rather than a sphere
            # about its handle (which also covers fruit beside a docked knife).
            blade = self.blade_mesh.vertices

            def bounds(transform):
                world = blade @ Rotation.from_quat(transform[3:]).as_matrix().T + transform[:3]
                return world.min(0), world.max(0)

            b0, b1 = bounds(pose[0]), bounds(end[0])
            arc = dt * np.linalg.norm(speed[0, 3:]) * np.linalg.norm(blade, axis=1).max()
            away = np.any(
                (np.minimum(b0[0], b1[0]) - arc > hi + 2 * GRID_SPACING)
                | (np.maximum(b0[1], b1[1]) + arc < lo - 2 * GRID_SPACING)
            )
            radii = np.r_[np.full(len(pose) - 1, 0.045), 0.13]
            centers = np.vstack((pose[1:, :3], bowl_motion[0][:3]))
            final = np.vstack((end[1:, :3], bowl_motion[0][:3] + dt * bowl_motion[1][:3]))
            distance = np.linalg.norm(
                np.maximum(0.0, np.maximum(lo - np.maximum(centers, final), np.minimum(centers, final) - hi)),
                axis=1,
            )
            if away and np.all(distance > radii + 2 * GRID_SPACING):
                return
        self.resting_bounds = None
        self.advance(pose, speed, end, dt, bowl_motion)
        if not allow_sleep or self.pad_loads.any():
            self.resting_steps = 0
            return
        q = self.state.particle_q.numpy()
        board, half = self.board_box
        grounded = abs(q[:, 2].min() - board[2] - half[2]) < 0.0001 and np.all(
            np.abs(q[:, :2] - board[:2]) <= half[:2]
        )
        if (
            grounded
            and np.linalg.norm(q - self.other.particle_q.numpy(), axis=1).max() < 5.0e-6
            and np.linalg.norm(self.state.particle_qd.numpy(), axis=1).max() < 0.001
        ):
            if self.resting_steps == 0:
                self.resting_reference = q.copy()
            self.resting_steps += 1
            if np.max(np.linalg.norm(q - self.resting_reference, axis=1)) > 0.00002:
                self.resting_steps = 0
            if self.resting_steps >= 30:
                self.resting_bounds = (q.min(0), q.max(0))
        else:
            self.resting_steps = 0

    def _gel_contact(self, poses, twists, dt):
        """Compliant unilateral pad contact on the corotational particle domain.

        Each occupied surface cell contributes its projected particle area.
        Integrate the resulting force and moment in the domain's rigid modes;
        the Newton MPM update advances its particles, strain and board contacts.
        """
        q = self.state.particle_q.numpy().astype(float)
        center = q.mean(0)
        offset = q - center
        self.pad_loads.fill(0.)
        self.pad_depth.fill(0.0)
        radius = np.linalg.norm(offset, axis=1).max() + .025
        if np.all(np.linalg.norm(poses[:, :3]-center, axis=1) > radius):
            if self.gel_shear_origins is not None:
                self.gel_shear_origins.fill(np.nan)
            return
        mass = MASS * len(q)
        moment = MASS * (offset.T @ offset)
        inv_inertia = np.linalg.inv(np.trace(moment)*np.eye(3) - moment)
        v = self.state.particle_qd.numpy().astype(float)
        linear = v.mean(0)
        angular = inv_inertia @ (MASS * np.cross(offset, v).sum(0))
        contacts = []
        spin_radii = np.zeros(2)
        # Only compressive contact points retain tangential displacement.
        # Release clears the bristles; saturation allows Coulomb sliding.
        origins = self.gel_shear_origins
        previous_origins = origins.copy()
        origins.fill(np.nan)
        for i, (pose, twist) in enumerate(zip(poses, twists)):
            if np.linalg.norm(pose[:3]-center) > radius:
                continue
            rotation = Rotation.from_quat(pose[3:]).as_matrix()
            normal = -rotation[:, 2]
            local = (q - pose[:3]) @ rotation
            depth = local[:, 2] + SPACING/2
            patch = (np.abs(local[:, :2]) <= np.array(self.pad_size)/2).all(1)
            if not patch.any() or (center-pose[:3]) @ normal < 0:
                continue
            self.pad_depth[i] = max(0.0, depth[patch].max())
            patch &= (depth > 0) & (depth < 0.008)
            if not patch.any():
                continue
            selected = np.flatnonzero(patch)
            # One surface sample per footprint cell, with deepest gel indentation.
            order = selected[np.argsort(-depth[selected])]
            cells = np.floor((local[order,:2]+np.array(self.pad_size)/2)/SPACING).astype(int)
            _, unique = np.unique(cells,axis=0,return_index=True)
            points = order[unique]
            # Each sampled cell represents finite gel area. Integrating
            # Coulomb traction over an equivalent circular patch gives 2R/3.
            spin_radii[i] = (2.0 / 3.0) * np.sqrt(len(points) * SPACING**2 / np.pi)
            prior = previous_origins[i, selected]
            tangential_slip = np.where(np.isfinite(prior), local[selected, :2] - prior, 0.0)
            tangential_slip *= np.minimum(
                1.0, 0.0015 / np.maximum(np.linalg.norm(tangential_slip, axis=1, keepdims=True), 1.0e-10)
            )
            origins[i, selected] = local[selected, :2] - tangential_slip
            # Independent pressure patches resist rotation through their actual
            # lever arms; two point contacts would leave a free pitching axis.
            quadrant = (local[points,0] > 0).astype(int) + 2*(local[points,1] > 0)
            for region in np.unique(quadrant):
                patch_ids = points[quadrant == region]
                compression = np.minimum(depth[patch_ids], .004)
                area = len(patch_ids)*SPACING**2
                stiffness = GEL_STIFFNESS_PER_AREA * area
                location = np.average(q[patch_ids], axis=0, weights=compression)
                arm = location - center
                velocity = twist[:3] + np.cross(twist[3:], location-pose[:3])
                shear = np.average(local[patch_ids, :2] - origins[i, patch_ids], axis=0, weights=compression)
                velocity -= rotation[:, :2] @ shear * (0.35 / dt)
                skew = np.cross(arm, np.eye(3)).T
                effective = np.eye(3)/mass - skew @ inv_inertia @ skew
                basis = rotation[:, :2]
                tangent_response = basis @ np.linalg.solve(basis.T @ effective @ basis, basis.T)
                contacts.append(
                    (i, arm, normal, velocity, effective, stiffness, compression.mean(), tangent_response)
                )
        if not contacts:
            return
        before_v, before_w = linear.copy(), angular.copy()
        impulses = np.zeros((len(contacts),3))
        spin_impulses = np.zeros(2)
        pad_normals = -Rotation.from_quat(poses[:, 3:]).as_matrix()[:, :, 2]
        owners = np.array([contact[0] for contact in contacts])
        # Implicit Kelvin-Voigt normal response and a Coulomb tangential disk.
        # Iteration couples opposing pads through the measured mass and inertia.
        for _ in range(7):
            for j, (i, arm, normal, pad_v, effective, k, depth, tangent_response) in enumerate(contacts):
                # Newton applies gravity in the upcoming particle update. Solve
                # friction against the free end-of-step velocity, including weight.
                relative = linear + np.cross(angular, arm) - pad_v + [0., 0., -9.81 * dt]
                compliance = 1. / (dt * (2*np.sqrt(k*mass) + dt*k))
                old = impulses[j]
                jn = max(0., old @ normal + (dt*k*depth*compliance -
                         relative @ normal - compliance*(old @ normal)) /
                         (normal @ effective @ normal + compliance))
                # Solve on the two-dimensional tangent plane after applying
                # the normal impulse; the full inverse mixes normal and shear.
                post_normal = relative + effective @ (normal * (jn - old @ normal))
                tangential = old - normal * (old @ normal) - tangent_response @ post_normal
                tangential *= min(1., .85*jn / max(1.e-12,np.linalg.norm(tangential)))
                impulse = normal*jn + tangential
                change = impulse - old
                linear += change/mass
                angular += inv_inertia @ np.cross(arm,change)
                impulses[j] = impulse
            for i in np.flatnonzero(spin_radii):
                normal = pad_normals[i]
                limit = 0.85 * spin_radii[i] * (impulses[owners == i] @ normal).sum()
                speed = (angular - twists[i, 3:]) @ normal
                torque = np.clip(spin_impulses[i] - speed / (normal @ inv_inertia @ normal), -limit, limit)
                angular += inv_inertia @ normal * (torque - spin_impulses[i])
                spin_impulses[i] = torque
        for impulse, (i, _, normal, *_) in zip(impulses, contacts):
            self.pad_loads[i] += impulse @ normal / dt
        v += linear-before_v + np.cross(angular-before_w,offset)
        self.state.particle_qd.assign(v.astype(np.float32))

    def _sweep(self, before, start_pose, dt):
        from .jam_ccd import swept_rigid_contact

        velocity_before = self.other.particle_qd.numpy()
        wp.launch(
            swept_rigid_contact,
            len(self.ids),
            [
                before, self.other.particle_q, self.other.particle_qd,
                self.other.mpm.particle_qd_grad, self.other.particle_qd, 0,
                self.ccd_mesh.id, 0, start_pose, self.ccd_end,
                SPACING / 2, self.blade_friction, dt, self.ccd_counts,
            ],
            device=self.model.device,
        )

        # CCD acts only on the knife. Include its velocity impulses alongside
        # the native MPM collider impulses and the finite cut-face contacts.
        self.blade_impulse -= MASS * (self.other.particle_qd.numpy() - velocity_before).sum(axis=0, dtype=float)

    def _blade_section(self, local):
        """Z interval inside the finite blade at each particle's local XY."""
        planes = self.blade_planes
        nz = planes[:, 2]
        xy = local[:, :2] @ planes[:, :2].T + planes[:, 3] - SPACING / 2
        upper = np.min(-xy[:, nz > 1.e-6] / nz[nz > 1.e-6], axis=1)
        lower = np.max(-xy[:, nz < -1.e-6] / nz[nz < -1.e-6], axis=1)
        footprint = (lower <= upper) & np.all(xy[:, np.abs(nz) <= 1.e-6] <= 0, axis=1)
        return lower, upper, footprint

    def _resolve_cut_side(self, end, twist):
        """The two freshly cut lips contact opposite faces of the thin blade."""
        rotation = Rotation.from_quat(end[3:]).as_matrix()
        q = self.other.particle_q.numpy().astype(float)
        local = (q - end[:3]) @ rotation
        lower, upper, footprint = self._blade_section(local)
        z = local[:, 2]
        side = self.blade_side
        depth = upper - z if side > 0 else z - lower
        # A local contact safeguard for the native grid/CCD. It cannot attract
        # distant grains or transmit load beyond the actual blade footprint.
        hit = footprint & (depth > 0) & (depth < 4*SPACING)
        # Grid interpolation also touches the cells adjacent to the cutting
        # edge. A wrong-side grain there would tether an entire firm piece
        # to a withdrawing knife. Resolve only such crossings in the halo.
        outline_gap = (local[:, :2] @ self.blade_outline[:, :2].T + self.blade_outline[:,2]).max(axis=1)
        crossed_edge = (~footprint) & (side*z < 0) & (np.abs(z) < 3*SPACING) & (outline_gap <= GRID_SPACING)
        if crossed_edge.any():
            face_z = self.blade_thickness_bounds[1 if side>0 else 0] + side*SPACING/2
            depth[crossed_edge] = side*(face_z-z[crossed_edge])
            hit |= crossed_edge
        if not hit.any():
            return
        normal = side * rotation[:, 2]
        q[hit] += depth[hit, None] * normal
        v = self.other.particle_qd.numpy()
        tool_velocity = twist[:3] + np.cross(twist[3:], q[hit] - end[:3])
        closing = np.minimum((v[hit] - tool_velocity) @ normal, 0.)
        dv = -closing[:,None] * normal
        v[hit] += dv
        self.blade_impulse -= MASS * dv.sum(axis=0)
        self.other.particle_q.assign(q.astype(np.float32))
        self.other.particle_qd.assign(v)

    def _support_displacement(self, goal, end):
        """Resolve unilateral support for a detached slice against broad contacts.

        A frictionless normal correction distributes face contact through the
        flesh. It is active only on geometric penetration, never pulls the
        slice and leaves tangential slide and rotation to MPM.
        """
        shift = np.zeros(3)
        if self.board_box is None:
            shift[2] = max(0.0, -goal[:, 2].min())
        else:
            center, half = self.board_box
            on_board = np.all(np.abs(goal[:, :2] - center[:2]) <= half[:2], axis=1)
            if np.any(on_board):
                shift[2] = max(0.0, center[2] + half[2] - goal[on_board, 2].min())

        rotation = Rotation.from_quat(end[3:]).as_matrix()
        local = (goal + shift - end[:3]) @ rotation
        # Interior knife motion is resolved by MPM as it penetrates the fruit.
        # Transfer broad-face support only when the tool abuts an exterior face.
        if not self.detached_slice or min(np.mean(local[:, 2] < 0), np.mean(local[:, 2] > 0)) > 0.02:
            return shift
        lower, upper, footprint = self._blade_section(local)
        inside = footprint & (lower <= local[:, 2]) & (local[:, 2] <= upper)
        if np.any(inside):
            if local[:, 2].mean() >= 0:
                penetration = (upper[inside] - local[inside, 2]).max()
            else:
                penetration = (lower[inside] - local[inside, 2]).min()
            shift += penetration * rotation[:, 2]
        return shift

    def _board_friction_impulse(self, positions, center, inertia, velocity, omega, dt):
        """Mass-normalized friction impulses on the board contact patch."""
        top = 0.0
        contact = np.ones(len(positions), dtype=bool)
        if self.board_box is not None:
            midpoint, half = self.board_box
            top = midpoint[2] + half[2]
            contact = np.all(np.abs(positions[:, :2] - midpoint[:2]) <= half[:2], axis=1)
        contact &= positions[:, 2] <= top + SPACING / 2
        if not contact.any():
            return np.zeros(3), np.zeros(3)
        arm = positions[contact].mean(0) - center
        patch_velocity = velocity + np.cross(omega, arm)
        if patch_velocity[2] > 9.81 * dt:
            return np.zeros(3), np.zeros(3)
        skew = np.cross(arm, np.eye(3)).T
        effective = np.eye(3) - skew @ np.linalg.solve(inertia, skew)
        tangent = np.linalg.solve(effective[:2, :2], -patch_velocity[:2])
        budget = self.board_friction * 9.81 * dt
        impulse = np.r_[tangent * min(1., budget / max(1.e-12, np.linalg.norm(tangent))), 0.]
        angular = np.linalg.solve(inertia, np.cross(arm, impulse))
        # Finite support patches of yielding fruit dissipate rolling motion.
        # Cap the opposing moment by the load times a half-particle lever arm.
        spin = omega + angular
        rolling = -inertia @ np.r_[spin[:2], 0.]
        limit = 0.5 * SPACING * 9.81 * dt
        rolling *= min(1., limit / max(1.e-12, np.linalg.norm(rolling)))
        if self.incising and self.board_box is not None:
            # A supported remnant can resist the knife's pitching moment by
            # shifting its normal load across the board contact footprint.
            # Normal tractions contribute no yaw moment.
            midpoint, half = self.board_box
            on_board = np.all(np.abs(positions[:, :2] - midpoint[:2]) <= half[:2], axis=1)
            depth = (SPACING + GRID_SPACING) / 2
            patch = positions[on_board & (positions[:, 2] <= top + depth), :2]
            inverse = np.linalg.inv(inertia)
            residual_spin = (spin + inverse @ rolling)[:2]
            torque = np.linalg.solve(inverse[:2, :2], -residual_spin)
            limit = self._support_moment_limit(patch, center[:2], torque, 9.81 * dt)
            rolling[:2] += torque * min(1., limit / max(np.linalg.norm(torque), 1e-12))
        # Opposite tangential tractions on a finite contact patch resist yaw
        # even when their net force is zero. Use the measured patch radius
        # and the friction budget left after sliding at the patch center.
        arms = positions[contact, :2] - positions[contact, :2].mean(axis=0)
        patch_radius = np.linalg.norm(arms, axis=1).mean()
        budget_left = np.sqrt(max(0.0, budget**2 - impulse[:2] @ impulse[:2]))
        yaw_limit = budget_left * patch_radius
        yaw_axis = np.linalg.solve(inertia, [0., 0., 1.])
        spin_after_rolling = spin + np.linalg.solve(inertia, rolling)
        yaw_impulse = np.clip(-spin_after_rolling[2] / yaw_axis[2], -yaw_limit, yaw_limit)
        return impulse, angular + np.linalg.solve(inertia, rolling) + yaw_impulse * yaw_axis

    @staticmethod
    def _support_moment_limit(patch, center, torque, normal_impulse):
        magnitude = np.linalg.norm(torque)
        if len(patch) < 3 or magnitude < 1e-12:
            return 0.
        try:
            planes = ConvexHull(patch).equations
        except QhullError:
            return 0.
        clearance = -(planes[:, :2] @ center + planes[:, 2])
        if clearance.min() < 0:
            return 0.
        direction = np.array([-torque[1], torque[0]]) / magnitude
        slope = planes[:, :2] @ direction
        forward = slope > 1e-12
        return normal_impulse * np.min(clearance[forward] / slope[forward])

    def _clear_of_blade(self, local):
        low, high = self.blade_bounds
        near = np.all((local >= low - GRID_SPACING) & (local <= high + GRID_SPACING), axis=1)
        if not near.any():
            return True
        planes = self.blade_planes
        return bool(np.all((local[near] @ planes[:, :3].T + planes[:, 3]).max(axis=1) > GRID_SPACING))

    def _stick_supported_patch(self, dt):
        """Static board contact if its friction and pressure can balance the step."""
        q = self.other.particle_q.numpy().astype(float)
        board, half = self.board_box
        on_board = np.all(np.abs(q[:, :2] - board[:2]) <= half[:2], axis=1)
        height = q[:, 2] - board[2] - half[2]
        if not np.any(on_board & (height <= SPACING / 2)):
            return
        # The native grid transfers load across the first particle layer.
        # Particle centers at the very lowest height alone can be just the stem.
        # Include half of a grid cell around the actual contacting samples;
        # the Q1 interpolation distributes normal load over that footprint.
        patch = q[on_board & (height <= (SPACING + GRID_SPACING) / 2), :2]
        if len(patch) < 3:
            return
        center = q.mean(0)
        offset = q - center
        tensor = offset.T @ offset / len(q)
        inertia = np.trace(tensor) * np.eye(3) - tensor
        before = self.state.particle_q.numpy()
        movement = (q - before) / dt
        translation = movement.mean(0)
        spin = np.linalg.solve(inertia, np.cross(offset, movement).mean(0))
        normal = 9.81 * dt
        if translation[2] > normal:
            return
        impulse = np.r_[-translation[:2], 0.]
        moment = -inertia @ spin - np.cross([0., 0., board[2] + half[2] - center[2]], impulse)
        radius = np.linalg.norm(patch - patch.mean(0), axis=1).mean()
        if radius < 1e-8 or np.hypot(np.linalg.norm(impulse), moment[2] / radius) > self.board_friction * normal:
            return
        try:
            planes = ConvexHull(patch).equations
        except QhullError:
            return
        pressure_center = center[:2] + np.array([-moment[1], moment[0]]) / normal
        if np.any(planes[:, :2] @ pressure_center + planes[:, 2] > 0):
            return
        # Remove only the supported rigid modes; retain vertical motion and
        # internal strain. The inequalities above release a sliding/tipping piece.
        correction = dt * (impulse - np.cross(spin, offset))
        q += correction
        q[:, 2] += max(0., -np.min(q[on_board, 2] - board[2] - half[2]))
        self.other.particle_q.assign(q.astype(np.float32))
        velocity = self.other.particle_qd.numpy().astype(float)
        omega = np.linalg.solve(inertia, np.cross(offset, velocity).mean(0))
        velocity -= np.cross(omega, offset)
        velocity[:, :2] -= velocity[:, :2].mean(0)
        self.other.particle_qd.assign(velocity.astype(np.float32))

    def _limit_material_strain(self, dt, end):
        """Compliant particle shape matching in the freely moving material frame.

        Use a uniform correction so the internal solve preserves center of mass
        and exerts zero net torque. Sweep the correction against the stationary
        end-of-step blade, then restore the native knife and board contacts.
        """
        positions = self.other.particle_q.numpy().astype(np.float64)
        center = positions.mean(axis=0)
        offset = positions - center
        rotation = self.material_rotation(offset)
        goal = self.rest_centered @ rotation + center
        stiffness_dt2 = (FIRM_SHAPE_FREQUENCY * dt) ** 2
        fraction = stiffness_dt2 / (1.0 + stiffness_dt2)
        delta = fraction * (goal - positions)
        wp.copy(self.before_strain, self.other.particle_q)
        corrected = positions + delta
        # The native contact solve supplies velocity. Keep depenetration
        # separate so resolving a positional overlap cannot add kinetic energy.
        corrected += self._support_displacement(corrected, end)
        # In a free, supported piece the native MPM position step precedes this
        # contact solve. Apply board friction to the actual patch displacement
        # as well, so a resting patch with zero end velocity cannot creep.
        vertices = (corrected - end[:3]) @ Rotation.from_quat(end[3:]).as_matrix()
        clear = self._clear_of_blade(vertices)
        passive = clear and self.board_box is not None and not self.incising and not self.pad_loads.any()
        if passive:
            movement = (corrected - self.state.particle_q.numpy()) / dt
            moved_offset = corrected - corrected.mean(axis=0)
            tensor = moved_offset.T @ moved_offset
            moved_inertia = np.trace(tensor) * np.eye(3) - tensor
            moved_spin = np.linalg.solve(moved_inertia, np.cross(moved_offset, movement).sum(axis=0))
            slide, turn = self._board_friction_impulse(
                corrected, corrected.mean(0), moved_inertia / len(positions), movement.mean(0), moved_spin, dt,
            )
            corrected += dt * (slide + np.cross(turn, moved_offset))
            corrected += self._support_displacement(corrected, end)
        self.other.particle_q.assign(corrected.astype(np.float32))
        velocity = self.other.particle_qd.numpy().astype(np.float64)
        relative = velocity - velocity.mean(axis=0)
        moment = offset.T @ offset
        inertia = np.trace(moment) * np.eye(3) - moment
        omega = np.linalg.solve(inertia, np.cross(offset, relative).sum(axis=0))
        spin = np.cross(omega, np.eye(3)).T
        shear_velocity = relative - offset @ spin.T
        # Dampen unresolved shear, preserving free translation and spin.
        velocity += (1.0 - fraction) * delta / dt - fraction * shear_velocity
        friction, angular = self._board_friction_impulse(
            corrected, corrected.mean(axis=0), inertia / len(positions), velocity.mean(0), omega, dt,
        )
        velocity += friction + np.cross(angular, offset)
        if passive:
            board_center, half = self.board_box
            on_board = np.all(np.abs(corrected[:, :2] - board_center[:2]) <= half[:2], axis=1)
            if np.any(on_board & (corrected[:, 2] <= board_center[2] + half[2] + SPACING / 2)):
                # Reconcile translation with the actual supported positions.
                velocity += (corrected - self.state.particle_q.numpy()).mean(0) / dt - velocity.mean(0)
        spin += np.cross(angular, np.eye(3)).T
        self.other.particle_qd.assign(velocity.astype(np.float32))
        mpm = self.other.mpm
        wp.launch(
            _project_material_history, len(self.ids),
            [mpm.particle_elastic_strain, mpm.particle_qd_grad, mpm.particle_stress,
             wp.mat33(rotation.T.flatten()), wp.mat33(spin.flatten()), fraction],
            device=self.model.device,
        )
        self._sweep(self.before_strain, self.ccd_end, dt)
        self.solver.project_outside(self.other, self.other, dt)
        if passive:
            self._stick_supported_patch(dt)

    def _elastic_velocity(self, dt):
        """Corotational restoring force against grid-scale numerical tearing.

        Each cut domain has its own rest coordinates. Best-fit rigid translation
        and rotation are zero-energy modes. Only velocity is updated, and the
        subsequent Newton MPM solve handles tool and board contact.
        """
        positions = self.state.particle_q.numpy().astype(np.float64)
        velocity = self.state.particle_qd.numpy().astype(np.float64)
        offset = positions - positions.mean(axis=0)
        displacement = self.fitted_reference(positions) - positions
        relative = velocity - velocity.mean(axis=0)
        moment = offset.T @ offset
        inertia = np.trace(moment) * np.eye(3) - moment
        omega = np.linalg.solve(inertia, np.cross(offset, relative).sum(axis=0))
        deformation_rate = relative - np.cross(omega, offset)
        # A damped, implicit spring update for the unresolved elastic mode.
        frequency = 55.0
        damping = 1.4 * frequency
        increment = dt * (frequency**2 * displacement - damping * deformation_rate)
        self.state.particle_qd.assign(
            (velocity + increment / (1 + dt * damping + (dt * frequency) ** 2)).astype(np.float32)
        )

    def material_rotation(self, offset):
        u, _, vh = np.linalg.svd(self.rest_centered.T @ offset)
        u[:, -1] *= np.linalg.det(u @ vh)
        return u @ vh

    def fitted_reference(self, positions):
        center = positions.mean(axis=0)
        return self.rest_centered @ self.material_rotation(positions - center) + center

    def split(self, x, normal=(1.0, 0.0, 0.0), *, material_plane=False):
        q = self.state.particle_q.numpy()
        v = self.state.particle_qd.numpy()
        fields = {k: getattr(self.state.mpm, k).numpy() for k in STATE_FIELDS}
        # Partition at the measured end-of-cut positions. This keeps particles
        # already displaced around one side of the blade on that same side.
        right = (self.reference if material_plane else q) @ normal > x
        if min(right.sum(), (~right).sum()) < 30:
            raise RuntimeError("Blade missed the fruit or only grazed its tip")
        children = []
        for mask in (~right, right):
            child = Piece(
                self.ids[mask],
                q[mask],
                v[mask],
                self.model.device,
                self.blade_mesh,
                self.board_box,
                None if self.reference is None else self.reference[mask],
                self.pad_size,
                self.bowl_mesh,
            )
            for k, values in fields.items():
                getattr(child.state.mpm, k).assign(values[mask])
            children.append(child)
        children[1].detached_slice = True
        return children

class Incision:
    """Equal-and-opposite cohesive impulses on material links below the blade."""

    def __init__(self, body, sliced, blade_vertices):
        self.body, self.sliced = body, sliced
        links = cKDTree(body.reference).sparse_distance_matrix(
            cKDTree(sliced.reference),
            1.05 * SPACING,
            output_type="coo_matrix",
        )
        self.a, self.b = links.row, links.col
        if not self.a.size:
            raise ValueError("Cut plane has no crossing material links")
        self.rest = sliced.reference[self.b] - body.reference[self.a]
        self.section = ConvexHull(blade_vertices[:, :2]).equations
        self.broken = np.zeros(len(self.a), dtype=bool)
        self.damage = np.zeros(len(self.a))
        self.prior_midpoints = None
        self.fracture_work = 0.0
        self.fracture_impulse = np.zeros(3)

    def close_intact_links(self):
        """Constrain tensile opening across intact links after both MPM grid solves."""
        live = ~self.broken
        if not live.any():
            return 0.
        a, b = self.a[live], self.b[live]
        qa, qb = (p.state.particle_q.numpy() for p in (self.body, self.sliced))
        rest = np.linalg.norm(self.rest[live], axis=1)
        # Equal-mass distance constraints. Edge coloring makes simultaneous
        # projections disjoint, including on a slanted cut through the lattice.
        if not hasattr(self, "_colors"):
            self._colors = []
            remaining = list(range(len(self.a)))
            while remaining:
                used_a, used_b, chosen, later = set(), set(), [], []
                for j in remaining:
                    if self.a[j] in used_a or self.b[j] in used_b:
                        later.append(j)
                    else:
                        used_a.add(self.a[j])
                        used_b.add(self.b[j])
                        chosen.append(j)
                self._colors.append(np.asarray(chosen))
                remaining = later
        for _ in range(12):
            for color in self._colors:
                edges = color[live[color]]
                ia, ib = self.a[edges], self.b[edges]
                d = qb[ib] - qa[ia]
                length = np.linalg.norm(d, axis=1)
                excess = np.maximum(length - 1.08 * np.linalg.norm(self.rest[edges], axis=1), 0.)
                move = (0.5 * excess / np.maximum(length, 1e-12))[:, None] * d
                qa[ia] += move
                qb[ib] -= move
            extension = np.max(np.linalg.norm(qb[b] - qa[a], axis=1) - rest)
            if extension <= 0.08 * SPACING + 1e-5:
                break
        self.body.state.particle_q.assign(qa)
        self.sliced.state.particle_q.assign(qb)
        return float(extension)

    def finishing_draw(self, blade_pose):
        """Find a short board-parallel draw that brings the edge to intact links."""
        live = ~self.broken
        if not live.any():
            return np.zeros(3)
        qa = self.body.state.particle_q.numpy()[self.a[live]]
        qb = self.sliced.state.particle_q.numpy()[self.b[live]]
        rotation = Rotation.from_quat(blade_pose[3:]).as_matrix()
        mids = ((qa + qb) / 2 - blade_pose[:3]) @ rotation
        tangent = np.cross([0., 0., 1.], rotation[:, 2])
        length = np.linalg.norm(tangent)
        if length < 1e-8:
            return np.zeros(3)
        tangent /= length
        # Rank reachable edge positions by links swept, residual distance,
        # then travel. A curved blade often needs a draw to finish its heel.
        best = None
        for distance in np.arange(-0.032, 0.033, 0.002):
            shifted = mids - (distance * tangent) @ rotation
            gap = (shifted[:, :2] @ self.section[:, :2].T + self.section[:, 2]).max(axis=1)
            deficit = np.maximum(gap - SPACING / 4, np.abs(shifted[:, 2]) - 2 * SPACING)
            score = (int(np.sum(deficit > 0)), float(np.maximum(0, deficit).sum()), abs(distance))
            if best is None or score < best[0]:
                best = score, distance
        return best[1] * tangent

    def apply(self, end, twist, dt):
        qa, qb = (p.state.particle_q.numpy() for p in (self.body, self.sliced))
        x, y = qa[self.a], qb[self.b]
        rotation = Rotation.from_quat(end[3:]).as_matrix()
        midpoints = (x + y) / 2
        local = (midpoints - end[:3]) @ rotation
        distances = local[:, :2] @ self.section[:, :2].T + self.section[:, 2]
        face = distances.argmax(axis=1)
        gap = distances[np.arange(len(face)), face] - SPACING / 2
        near = np.abs(local[:, 2]) < 2.5 * SPACING
        # A finite cohesive zone ahead of the cutting edge consumes work as
        # material opens, once per new area. Apply the corresponding load to
        # the particles before MPM solves the board/knife contacts.
        damage = np.where(near, np.clip(1.0 - gap / (1.5 * SPACING), 0.0, 1.0), 0.0)
        increment = np.maximum(damage - self.damage, 0.0)
        active = increment > 0
        va, vb = (p.state.particle_qd.numpy() for p in (self.body, self.sliced))
        if active.any():
            midpoint = midpoints[active]
            normal = (
                np.column_stack((self.section[face[active], :2], np.zeros(active.sum()))) @ rotation.T
            )
            tool_velocity = twist[:3] + np.cross(twist[3:], midpoint - end[:3])
            # Cohesive opening uses the displacement of the same material
            # links that the knife swept. The native grid velocity can differ
            # from their motion after positional board/contact projection.
            tissue_velocity = (np.zeros_like(midpoint) if self.prior_midpoints is None else
                               (midpoint - self.prior_midpoints[active]) / dt)
            closing = np.maximum(((tool_velocity - tissue_velocity) * normal).sum(axis=1), 0.0)
            # Illustrative specific cutting energy in J/m², not a measured
            # banana parameter. Regularization bounds the impulse at low speed.
            energy = COHESIVE_ENERGY_PER_AREA * SPACING**2 * increment[active]
            impulse = (energy / np.maximum(closing, 0.06) * (closing > 0))[:, None] * normal
            self.fracture_work += float((closing * (impulse * normal).sum(axis=1)).sum())
            reaction = -impulse.sum(axis=0)
            self.fracture_impulse += reaction
            for part, points, velocities in ((self.body, qa, va), (self.sliced, qb, vb)):
                # Scatter to the tissue near each link with a normalized kernel.
                # Each side receives half of the edge impulse.
                dist2 = ((midpoint[:, None] - points[None]) ** 2).sum(axis=2)
                weights = np.exp(-dist2 / (2 * (3 * SPACING) ** 2))
                weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1.0e-20)
                velocities += (weights.T @ impulse / (2 * MASS)).astype(np.float32)
                part.blade_impulse += reaction / 2
        self.prior_midpoints = midpoints
        self.damage = np.maximum(self.damage, damage)
        self.broken |= self.damage >= 1.0
        live = ~self.broken
        if not live.any():
            self.body.state.particle_qd.assign(va)
            self.sliced.state.particle_qd.assign(vb)
            return
        # Axial damped springs preserve linear and angular momentum. Each link
        # disappears irreversibly when its midpoint meets the finite blade.
        d = y[live] - x[live]
        length = np.linalg.norm(d, axis=1)
        direction = d / np.maximum(length[:, None], 1.0e-9)
        ia, ib = self.a[live], self.b[live]
        speed = ((vb[ib] - va[ia]) * direction).sum(axis=1)
        rate = LINK_FREQUENCY
        impulse = (
            0.5
            * dt
            * (rate**2 * (length - np.linalg.norm(self.rest[live], axis=1)) + 2 * rate * speed)
            / (1 + rate * dt) ** 2
        )
        np.add.at(va, ia, impulse[:, None] * direction)
        np.add.at(vb, ib, -impulse[:, None] * direction)
        self.body.state.particle_qd.assign(va)
        self.sliced.state.particle_qd.assign(vb)


def resolve_piece_contact(first, second, dt):
    """Equal and opposite contact impulses between separated serving domains.

    The MPM models have independent grids after a cut. Use their advected
    particle hulls for unilateral contact when several slices share a bowl.
    """
    a, b = (p.state.particle_q.numpy().astype(float) for p in (first, second))
    gap = SPACING
    if np.any(a.min(0) > b.max(0) + gap) or np.any(b.min(0) > a.max(0) + gap):
        return 0.0
    hulls = []
    for p, q in ((first, a), (second, b)):
        # Hull vertices are material samples. Refit to the current MPM state.
        if not hasattr(p, "surface_ids"):
            p.surface_ids = ConvexHull(p.reference).vertices
        hulls.append(ConvexHull(q[p.surface_ids]))
    ca, cb = a.mean(0), b.mean(0)
    axes = np.vstack([h.equations[:, :3] for h in hulls])
    axes[(axes @ (cb - ca)) < 0] *= -1
    va, vb = a[first.surface_ids], b[second.surface_ids]
    pa, pb = va @ axes.T, vb @ axes.T
    minima, maxima = pb.min(0), pa.max(0)
    best = np.argmax(minima - maxima)
    depth = gap - (minima[best] - maxima[best])
    if depth <= 0.0:
        return 0.0
    n = axes[best]
    point = 0.5 * (
        va[pa[:, best] >= maxima[best] - SPACING].mean(0) + vb[pb[:, best] <= minima[best] + SPACING].mean(0)
    )
    bodies = []
    effective = np.zeros((3, 3))
    relative = np.zeros(3)
    for piece, q, center, sign in ((first, a, ca, -1), (second, b, cb, 1)):
        mass = len(q) * MASS
        local = q - center
        arm = point - center
        moment = MASS * (local.T @ local)
        inverse = np.linalg.inv(np.eye(3) * np.trace(moment) - moment)
        velocity = piece.state.particle_qd.numpy().astype(float)
        angular = inverse @ (MASS * np.cross(local, velocity).sum(0))
        relative += sign * (velocity.mean(0) + np.cross(angular, arm))
        skew = np.cross(arm, np.eye(3)).T
        effective += np.eye(3) / mass - skew @ inverse @ skew
        bodies.append((piece, velocity, local, arm, mass, inverse, sign))
    impulse_n = max(0.0, -(relative @ n) / (n @ effective @ n))
    tangent = relative - n * (relative @ n)
    magnitude = np.linalg.norm(tangent)
    impulse = n * impulse_n
    if magnitude > 1.0e-7:
        t = tangent / magnitude
        impulse -= t * min(0.45 * impulse_n, magnitude / (t @ effective @ t))
    # Split position correction from restitution. The two free domains share
    # the separation in inverse-mass proportion and receive no launch energy.
    total_inverse = sum(1 / body[4] for body in bodies)
    for piece, v, local, arm, mass, inverse, sign in bodies:
        shift = sign * n * depth / (mass * total_inverse)
        piece.state.particle_q.assign((piece.state.particle_q.numpy() + shift).astype(np.float32))
        dv = impulse / mass + np.cross(inverse @ np.cross(arm, impulse), local)
        piece.state.particle_qd.assign((v + sign * dv).astype(np.float32))
    return float(impulse_n)
