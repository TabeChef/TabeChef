"""PBF against the measured deforming visual skin of a VBD paper cup.

The surface comes from the same shell nodes as rendering and tactile geometry.
This prototype is one-way and must not be called loaded-cup force validation.
"""
import numpy as np
import warp as wp
from envs.coffee.coffee_fluid import ExtractionFluid


@wp.kernel
def _surface_motion(before:wp.array[wp.vec3],after:wp.array[wp.vec3],points:wp.array[wp.vec3],
                    tick:wp.array[int],steps:wp.array[int]):
    i=wp.tid();u=wp.min(float(tick[0]+1)/float(steps[0]),1.)
    points[i]=wp.lerp(before[i],after[i],u)


@wp.kernel
def _surface_clock(tick:wp.array[int]):
    tick[0]+=1


class DeformableCupFluid(ExtractionFluid):
    def __init__(self,vertices,faces,particles,*,spacing=.0025,device='cuda:0'):
        count=len(particles)
        super().__init__(vertices,faces,volume_ml=count*spacing**3*1e6,spacing=spacing,
            dt=1/2400,iterations=4,device=device)
        if self.count!=count:raise ValueError('Liquid count must be a multiple of six')
        self.q.assign(np.asarray(particles,np.float32));self.active.fill_(1);self.velocity.zero_()
        self.plane_z=0.
        self.wall_before=wp.array(np.asarray(vertices,np.float32),dtype=wp.vec3,device=self.device)
        self.wall_after=wp.clone(self.wall_before)
        self.wall_tick=wp.zeros(1,dtype=int,device=self.device)
        self.wall_steps=wp.array([4],dtype=int,device=self.device)

    def set_surface_motion(self,before,after,steps):
        self.wall_before.assign(np.asarray(before,np.float32));self.wall_after.assign(np.asarray(after,np.float32))
        self.wall_tick.zero_();self.wall_steps.assign(np.asarray([steps],np.int32))

    def step(self):
        wp.launch(_surface_motion,len(self.wall_before),inputs=[self.wall_before,self.wall_after,
            self.mesh.points,self.wall_tick,self.wall_steps],device=self.device)
        self.mesh.refit();super().step()
        wp.launch(_surface_clock,1,inputs=[self.wall_tick],device=self.device)


def skin_from_nodes(nodes,model):
    triangles=nodes[model['visual_triangles']]
    tangent=triangles[:,1]-triangles[:,0]
    tangent/=np.maximum(np.linalg.norm(tangent,axis=1,keepdims=True),1e-15)
    normal=np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
    normal/=np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1e-15)
    basis=np.stack((tangent,np.cross(normal,tangent),normal),axis=1)
    return (np.einsum('ni,nij->nj',model['visual_weights'],triangles)
        +np.einsum('ni,nij->nj',model['visual_offsets'],basis)).astype(np.float32)
