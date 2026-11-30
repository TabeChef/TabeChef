"""Experimental global translation block for Newton's local VBD shell solve.

Internal membrane and bending energies are translation invariant. This block
minimizes the same inertial/contact energy along a shared translation, without
changing mass, material parameters, contact law or the inertial target.
Newton 1.6.1 adapter, restricted to a single unpinned shell. It uses private
VBD buffers and must be revalidated when
upgrading Newton.
"""
import numpy as np
import warp as wp
from newton.solvers import SolverVBD
from newton._src.solvers.vbd.solver_vbd import gather_particle_body_contact_force_and_hessian
from newton._src.solvers.vbd.rigid_vbd_kernels import _eval_soft_ef_contact


@wp.kernel
def _sum_contact_blocks(dt: float, count: wp.array[int], corners: wp.array[wp.vec3i],
        bary: wp.array[wp.vec3], q: wp.array[wp.vec3], prev: wp.array[wp.vec3],
        radius: wp.array[float], ke: wp.array[float], kd: wp.array[float], mu: wp.array[float],
        epsilon: float, shape_body: wp.array[int], body_q: wp.array[wp.transform],
        body_prev: wp.array[wp.transform], body_qd: wp.array[wp.spatial_vector],
        body_com: wp.array[wp.vec3], shapes: wp.array[int], positions: wp.array[wp.vec3],
        velocities: wp.array[wp.vec3], normals: wp.array[wp.vec3], margin: wp.array[float],
        total_f: wp.array[wp.vec3], total_h: wp.array[wp.mat33]):
    i = wp.tid()
    if i >= count[0]:
        return
    f, h, unused = _eval_soft_ef_contact(i, corners[i], bary[i], q, prev, radius,
        ke[i], kd[i], mu[i], epsilon, shape_body, body_q, body_prev, body_qd,
        body_com, shapes, positions, velocities, normals, margin, dt)
    # Under a shared translation all barycentric weights sum to one. Sum
    # each full contact block once, including its cross-vertex Hessian terms.
    wp.atomic_add(total_f, 0, f)
    wp.atomic_add(total_h, 0, h)


@wp.kernel
def _reduce(dt: float, q: wp.array[wp.vec3], inertia: wp.array[wp.vec3],
            mass: wp.array[float], force: wp.array[wp.vec3], hess: wp.array[wp.mat33],
            total_f: wp.array[wp.vec3], total_h: wp.array[wp.mat33]):
    i = wp.tid()
    w = mass[i]/(dt*dt)
    wp.atomic_add(total_f, 0, force[i]+w*(inertia[i]-q[i]))
    wp.atomic_add(total_h, 0, hess[i]+w*wp.identity(n=3, dtype=float))


@wp.kernel
def _solve(force: wp.array[wp.vec3], hess: wp.array[wp.mat33], shift: wp.array[wp.vec3]):
    shift[0] = wp.inverse(hess[0])*force[0]


@wp.kernel
def _apply(q: wp.array[wp.vec3], shift: wp.array[wp.vec3]):
    i = wp.tid()
    q[i] += shift[0]


class ShellContactAuditVBD(SolverVBD):
    """Read-only last-iteration contact/inertial residual for the free cup."""
    def __init__(self, model, **kwargs):
        super().__init__(model, **kwargs)
        self._all_particles = wp.array(np.arange(model.particle_count), dtype=wp.int32, device=self.device)
        self.audit_force = wp.zeros(model.particle_count, dtype=wp.vec3, device=self.device)
        self.audit_inertial = wp.zeros_like(self.audit_force)
        self.audit_dt = 0.

    def _solve_particle_iteration(self, state_in, state_out, contacts, dt, iter_num):
        super()._solve_particle_iteration(state_in, state_out, contacts, dt, iter_num)
        if iter_num != self.iterations-1 or contacts is None:
            return
        self._update_audit(state_in,state_out,contacts,dt)

    def _update_audit(self,state_in,state_out,contacts,dt):
        m = self.model
        full_surface = contacts._enable_rigid_soft_full_surface_contact
        # Match SolverVBD._solve_particle_iteration exactly: with an external
        # rigid solver, particles see the newly solved body pose and the input
        # pose is its previous-time anchor. Mixing these with body_q_prev gives
        # a spurious wall velocity in a coupled solve, including at rest.
        if self.integrate_with_external_rigid_solver:
            body_q=state_out.body_q
            body_prev=state_in.body_q
            body_qd=state_out.body_qd
        else:
            body_q=state_in.body_q
            body_prev=self.body_q_prev if m.body_count else None
            body_qd=state_in.body_qd
        self.particle_forces.zero_()
        self.particle_hessians.zero_()
        wp.launch(gather_particle_body_contact_force_and_hessian, dim=m.particle_count,
            inputs=[dt, self._all_particles, self.particle_q_prev, state_in.particle_q,
                self.friction_epsilon, m.particle_radius, contacts.soft_contact_indices,
                self._particle_contact_head, self._particle_contact_next,
                self.body_particle_contact_penalty_k, self.body_particle_contact_material_kd,
                self.body_particle_contact_material_mu, m.shape_body, body_q,
                body_prev, body_qd, m.body_com,
                contacts.soft_contact_shape, contacts.soft_contact_body_pos,
                contacts.soft_contact_body_vel, contacts.soft_contact_normal,
                m.shape_margin, contacts.soft_contact_barycentric],
            outputs=[self.particle_forces, self.particle_hessians], device=self.device)

        wp.copy(self.audit_force, self.particle_forces)
        wp.launch(_audit_inertial, dim=m.particle_count,
            inputs=[dt, state_in.particle_q, self.inertia, m.particle_mass, self.audit_inertial],
            device=self.device)
        self.audit_dt = dt


@wp.kernel
def _audit_inertial(dt: float, q: wp.array[wp.vec3], inertia: wp.array[wp.vec3],
                    mass: wp.array[float], out: wp.array[wp.vec3]):
    i=wp.tid()
    out[i]=mass[i]/(dt*dt)*(q[i]-inertia[i])


class ShellTranslationVBD(ShellContactAuditVBD):
    def __init__(self, model, rigid_modes=False, **kwargs):
        super().__init__(model, **kwargs)
        if np.any(model.particle_mass.numpy() <= 0):
            raise ValueError('Translation block requires an unpinned shell')
        self._all_particles = wp.array(np.arange(model.particle_count), dtype=wp.int32, device=self.device)
        self._translation_force = wp.zeros(1, dtype=wp.vec3, device=self.device)
        self._translation_hessian = wp.zeros(1, dtype=wp.mat33, device=self.device)
        self._translation_shift = wp.zeros(1, dtype=wp.vec3, device=self.device)
        self.rigid_modes=rigid_modes
        self._pivot=wp.vec3(*np.average(model.particle_q.numpy(),axis=0,weights=model.particle_mass.numpy()).tolist())
        self._rotation_force=wp.zeros_like(self._translation_force)
        self._rotation_hessian=wp.zeros_like(self._translation_hessian)
        self._cross_hessian=wp.zeros_like(self._translation_hessian)
        self._rotation_shift=wp.zeros_like(self._translation_shift)
        self._zero_force = wp.zeros(model.particle_count, dtype=wp.vec3, device=self.device)
        self._zero_hessian = wp.zeros(model.particle_count, dtype=wp.mat33, device=self.device)
        self.translation_enabled = True

    def _solve_particle_iteration(self, state_in, state_out, contacts, dt, iter_num):
        super()._solve_particle_iteration(state_in, state_out, contacts, dt, iter_num)
        if contacts is None or not self.translation_enabled:
            return
        m = self.model
        full_surface = contacts._enable_rigid_soft_full_surface_contact
        # Match SolverVBD._solve_particle_iteration exactly: with an external
        # rigid solver, particles see the newly solved body pose and the input
        # pose is its previous-time anchor. Mixing these with body_q_prev gives
        # a spurious wall velocity in a coupled solve, including at rest.
        if self.integrate_with_external_rigid_solver:
            body_q=state_out.body_q
            body_prev=state_in.body_q
            body_qd=state_out.body_qd
        else:
            body_q=state_in.body_q
            body_prev=self.body_q_prev if m.body_count else None
            body_qd=state_in.body_qd
        self.particle_forces.zero_()
        self.particle_hessians.zero_()
        wp.launch(gather_particle_body_contact_force_and_hessian, dim=m.particle_count,
            inputs=[dt, self._all_particles, self.particle_q_prev, state_in.particle_q,
                self.friction_epsilon, m.particle_radius, contacts.soft_contact_indices,
                self._particle_contact_head, self._particle_contact_next,
                self.body_particle_contact_penalty_k, self.body_particle_contact_material_kd,
                self.body_particle_contact_material_mu, m.shape_body, body_q,
                body_prev, body_qd, m.body_com,
                contacts.soft_contact_shape, contacts.soft_contact_body_pos,
                contacts.soft_contact_body_vel, contacts.soft_contact_normal,
                m.shape_margin, contacts.soft_contact_barycentric],
            outputs=[self.particle_forces, self.particle_hessians], device=self.device)
        self._translation_force.zero_()
        self._translation_hessian.zero_()
        if self.rigid_modes:
            if full_surface:raise ValueError('Rigid coarse block currently supports vertex contacts only')
            self._rotation_force.zero_();self._rotation_hessian.zero_();self._cross_hessian.zero_()
            wp.launch(_reduce_rigid,dim=m.particle_count,inputs=[dt,state_in.particle_q,self.inertia,
                m.particle_mass,self.particle_forces,self.particle_hessians,self._pivot,
                self._translation_force,self._translation_hessian,self._rotation_force,
                self._cross_hessian,self._rotation_hessian],device=self.device)
            wp.launch(_solve_rigid,dim=1,inputs=[self._translation_force,self._translation_hessian,
                self._rotation_force,self._cross_hessian,self._rotation_hessian,
                self._translation_shift,self._rotation_shift],device=self.device)
            wp.launch(_apply_rigid,dim=m.particle_count,inputs=[state_in.particle_q,
                self.particle_displacements,self._pivot,self._translation_shift,self._rotation_shift],device=self.device)
            wp.copy(state_out.particle_q,state_in.particle_q)
            if iter_num==self.iterations-1:self._update_audit(state_in,state_out,contacts,dt)
            return
        wp.launch(_reduce, dim=m.particle_count,
            inputs=[dt, state_in.particle_q, self.inertia, m.particle_mass,
                self._zero_force if full_surface else self.particle_forces,
                self._zero_hessian if full_surface else self.particle_hessians,
                self._translation_force, self._translation_hessian], device=self.device)
        if full_surface:
            wp.launch(_sum_contact_blocks, dim=contacts.soft_contact_max,
                inputs=[dt, contacts.soft_contact_count, contacts.soft_contact_indices,
                    contacts.soft_contact_barycentric, state_in.particle_q, self.particle_q_prev,
                    m.particle_radius, self.body_particle_contact_penalty_k,
                    self.body_particle_contact_material_kd, self.body_particle_contact_material_mu,
                    self.friction_epsilon, m.shape_body, body_q,
                    body_prev, body_qd, m.body_com,
                    contacts.soft_contact_shape, contacts.soft_contact_body_pos,
                    contacts.soft_contact_body_vel, contacts.soft_contact_normal, m.shape_margin,
                    self._translation_force, self._translation_hessian], device=self.device)
        wp.launch(_solve, dim=1, inputs=[self._translation_force, self._translation_hessian,
            self._translation_shift], device=self.device)
        wp.launch(_apply, dim=m.particle_count,
            inputs=[state_in.particle_q, self._translation_shift], device=self.device)
        # Native VBD reconstructs q from this persistent displacement buffer
        # after every colour. Keep both representations consistent.
        wp.launch(_apply, dim=m.particle_count,
            inputs=[self.particle_displacements, self._translation_shift], device=self.device)
        wp.copy(state_out.particle_q, state_in.particle_q)
        if iter_num==self.iterations-1:
            self._update_audit(state_in,state_out,contacts,dt)




@wp.kernel
def _reduce_rigid(dt:float,q:wp.array[wp.vec3],inertia:wp.array[wp.vec3],mass:wp.array[float],
        force:wp.array[wp.vec3],hess:wp.array[wp.mat33],pivot:wp.vec3,
        total_f:wp.array[wp.vec3],total_h:wp.array[wp.mat33],torque:wp.array[wp.vec3],
        cross_h:wp.array[wp.mat33],rot_h:wp.array[wp.mat33]):
    i=wp.tid();w=mass[i]/(dt*dt);r=q[i]-pivot
    f=force[i]+w*(inertia[i]-q[i]);h=hess[i]+w*wp.identity(n=3,dtype=float)
    skew=wp.skew(r)
    wp.atomic_add(total_f,0,f);wp.atomic_add(total_h,0,h)
    wp.atomic_add(torque,0,wp.cross(r,f))
    wp.atomic_add(cross_h,0,skew*h)
    wp.atomic_add(rot_h,0,-skew*h*skew)


@wp.kernel
def _solve_rigid(f:wp.array[wp.vec3],a:wp.array[wp.mat33],torque:wp.array[wp.vec3],
        b:wp.array[wp.mat33],c:wp.array[wp.mat33],shift:wp.array[wp.vec3],rotation:wp.array[wp.vec3]):
    inv_a=wp.inverse(a[0]);schur=c[0]-b[0]*inv_a*wp.transpose(b[0])
    omega=wp.inverse(schur)*(torque[0]-b[0]*inv_a*f[0])
    rotation[0]=omega
    shift[0]=inv_a*(f[0]-wp.transpose(b[0])*omega)


@wp.kernel
def _apply_rigid(q:wp.array[wp.vec3],displacement:wp.array[wp.vec3],pivot:wp.vec3,
        shift:wp.array[wp.vec3],rotation:wp.array[wp.vec3]):
    i=wp.tid();omega=rotation[0];angle=wp.length(omega);delta=shift[0]
    if angle>1.e-12:
        rot=wp.quat_from_axis_angle(omega/angle,angle)
        delta+=wp.quat_rotate(rot,q[i]-pivot)-(q[i]-pivot)
    q[i]+=delta
    displacement[i]+=delta
