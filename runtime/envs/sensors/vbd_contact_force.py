"""Read the VBD contact law at the solved proxy state, without modifying it.

Newton 1.6.1 has no public per-soft-contact force readback. This adapter calls
its own force evaluator using the same cached AVBD penalties, damping,
friction, previous positions and active particle-contact prefix as the solve.
It does not substitute FEM tactile forces or infer force from visual depth.
"""
import numpy as np
import warp as wp
from newton._src.solvers.vbd.rigid_vbd_kernels import _eval_soft_ef_contact


@wp.kernel
def _read_forces(
    ids:wp.array[int], q:wp.array[wp.vec3], prev:wp.array[wp.vec3], radius:wp.array[float],
    ke:wp.array[float],kd:wp.array[float],mu:wp.array[float],eps:float,
    shape_body:wp.array[int],body_q:wp.array[wp.transform],body_prev:wp.array[wp.transform],
    body_qd:wp.array[wp.spatial_vector],body_com:wp.array[wp.vec3],
    corners:wp.array[wp.vec3i],bary:wp.array[wp.vec3],shapes:wp.array[int],
    points:wp.array[wp.vec3],vel:wp.array[wp.vec3],normals:wp.array[wp.vec3],margin:wp.array[float],dt:float,
    out_point:wp.array[wp.vec3],out_force:wp.array[float],out_gap:wp.array[float],
):
    tid=wp.tid();i=ids[tid]
    force,_hessian,point=_eval_soft_ef_contact(i,corners[i],bary[i],q,prev,radius,
        ke[i],kd[i],mu[i],eps,shape_body,body_q,body_prev,body_qd,body_com,
        shapes,points,vel,normals,margin,dt)
    out_point[tid]=point
    out_force[tid]=wp.max(0.,wp.dot(force,normals[i]))
    cs=corners[i];weights=bary[i]
    pos=weights[0]*q[cs[0]];r=radius[cs[0]]
    if cs[1]>=0:
        pos+=weights[1]*q[cs[1]];r=wp.max(r,radius[cs[1]])
    if cs[2]>=0:
        pos+=weights[2]*q[cs[2]];r=wp.max(r,radius[cs[2]])
    out_gap[tid]=wp.dot(pos-point,normals[i])-r-margin[shapes[i]]


class VBDContactForceReader:
    def __init__(self,coupled,body_label='/bowl/'):
        self.coupled=coupled
        self.entry='soft'  # shared soft-body coupling configuration
        self.solver=coupled.solver(self.entry);self.model=self.solver.model
        self.bowl_shapes=np.array([i for i,n in enumerate(self.model.shape_label) if body_label in n])
        self.bodies=np.unique(self.model.shape_body.numpy()[self.bowl_shapes])
        if not len(self.bowl_shapes) or np.any(self.bodies<0):
            raise RuntimeError('Expected a kinematic bowl proxy in VBD')
        self.capacity=8192
        self.ids=wp.zeros(self.capacity,dtype=int,device=self.model.device)
        self.points=wp.zeros(self.capacity,dtype=wp.vec3,device=self.model.device)
        self.forces=wp.zeros(self.capacity,dtype=float,device=self.model.device)
        self.gaps=wp.zeros(self.capacity,dtype=float,device=self.model.device)
        self.separated=True;self.min_gap_m=np.inf

    def read(self,dt):
        solver=self.solver;model=self.model
        self.separated=True;self.min_gap_m=np.inf
        config=self.coupled._proxy_collision_configs[('robot',self.entry)]
        contacts=config.contacts
        if contacts is None:return np.empty((0,3)),np.empty(0)
        # Kinematic bodies have no rigid-side adjacency (zero inverse mass),
        # but their contacts are still consumed by the particle-side adjacency.
        # That path uses every record in the compact active contact prefix.
        count=int(contacts.soft_contact_count.numpy()[0])
        if count>self.capacity:raise RuntimeError('VBD force readback capacity exceeded')
        shapes=contacts.soft_contact_shape.numpy()[:count]
        chosen=np.flatnonzero(np.isin(shapes,self.bowl_shapes)).astype(np.int32)
        if not len(chosen):return np.empty((0,3)),np.empty(0)
        wp.copy(self.ids,wp.array(chosen,dtype=int,device=model.device),count=len(chosen))
        state=self.coupled.entry_state(self.entry,'output')
        wp.launch(_read_forces,dim=len(chosen),inputs=[self.ids,state.particle_q,solver.particle_q_prev,
            model.particle_radius,solver.body_particle_contact_penalty_k,
            solver.body_particle_contact_material_kd,solver.body_particle_contact_material_mu,
            float(solver.friction_epsilon),model.shape_body,state.body_q,solver._coupling_body_q_prev_snapshot,
            state.body_qd,model.body_com,contacts.soft_contact_indices,contacts.soft_contact_barycentric,
            contacts.soft_contact_shape,contacts.soft_contact_body_pos,contacts.soft_contact_body_vel,
            contacts.soft_contact_normal,model.shape_margin,float(dt)],outputs=[self.points,self.forces,self.gaps],device=model.device)
        points=self.points.numpy()[:len(chosen)].copy();forces=self.forces.numpy()[:len(chosen)].copy()
        self.min_gap_m=float(self.gaps.numpy()[:len(chosen)].min())
        self.separated=self.min_gap_m>.0008
        if not np.isfinite(forces).all():raise RuntimeError('Nonfinite VBD normal force')
        return points,forces
