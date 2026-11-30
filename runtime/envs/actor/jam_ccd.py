"""Swept particle/rigid mesh contact for thin jam colliders.

The native closest-point projection cannot detect a complete crossing of a
thin closed mesh. This adds a segment/triangle entry test in the measured
rigid frame, preserving tangential motion. No particle is attached to a body.
"""
import warp as wp


@wp.kernel
def bread_support_distances(positions: wp.array(dtype=wp.vec3),
                            particle_ids: wp.array(dtype=wp.int32),
                            mesh: wp.uint64, max_distance: float,
                            distances: wp.array(dtype=float)):
    i = wp.tid()
    point = positions[particle_ids[i]]
    hit = wp.mesh_query_point_no_sign(mesh, point, max_distance)
    distance = float(1.0)
    if hit.result:
        normal = wp.mesh_eval_face_normal(mesh, hit.face)
        if normal[2] > 0.:
            closest = wp.mesh_eval_position(mesh, hit.face, hit.u, hit.v)
            distance = wp.length(point - closest)
    distances[i] = distance


@wp.kernel
def swept_rigid_contact(
    before: wp.array(dtype=wp.vec3),
    positions: wp.array(dtype=wp.vec3),
    velocities: wp.array(dtype=wp.vec3),
    gradients: wp.array(dtype=wp.mat33),
    delta: wp.array(dtype=wp.vec3),
    density_correction: int,
    mesh: wp.uint64,
    body: int,
    start: wp.array(dtype=wp.transform),
    end: wp.array(dtype=wp.transform),
    radius: float,
    friction: float,
    dt: float,
    counters: wp.array(dtype=wp.int32),
):
    i=wp.tid()
    old=before[i]
    begin=start[body]
    if density_correction != 0:
        if wp.length_sq(delta[i]) <= 1.e-16:
            return
        old=positions[i]-delta[i]
        begin=end[body]
    p0=wp.transform_point(wp.transform_inverse(begin),old)
    p1=wp.transform_point(wp.transform_inverse(end[body]),positions[i])
    segment=p1-p0
    distance=wp.length(segment)
    if distance <= 1.e-9:
        return
    # Static plate/table start outside their physical particle margin; a
    # segment shorter than half that margin cannot enter the solid. During
    # density correction the endpoint bread mesh is fixed too. Native SDF
    # projection still handles any encroachment into the margin. Keep full
    # sweeps for rigid thin bodies and the deforming bread advection interval.
    if (body>=3 or (body==2 and density_correction!=0)) and distance<.5*radius:
        return
    direction=segment/distance
    hit=wp.mesh_query_ray(mesh,p0,direction,distance)
    if hit.result and wp.dot(hit.normal,direction)<-1.e-6:
        contact=p0+hit.t*direction
        n=hit.normal
        depth=wp.dot(p1-contact,n)
        if depth < radius:
            # Count entries and complete traversals independently. A full
            # traversal ends outside and is invisible to endpoint-only SDF.
            wp.atomic_add(counters,body*2,1)
            remaining=distance-hit.t-1.e-7
            if remaining>0.:
                exit_hit=wp.mesh_query_ray(mesh,contact+direction*1.e-7,direction,remaining)
                if exit_hit.result and wp.dot(exit_hit.normal,direction)>0.:
                    wp.atomic_add(counters,body*2+1,1)
            p1+=(radius-depth)*n
            positions[i]=wp.transform_point(end[body],p1)
            normal=wp.transform_vector(end[body],n)
            body_velocity=(wp.transform_point(end[body],contact)-wp.transform_point(start[body],contact))/dt
            body_velocity+=wp.transform_vector(end[body],wp.mesh_eval_velocity(mesh,hit.face,hit.u,hit.v))
            relative=velocities[i]-body_velocity
            vn=wp.dot(relative,normal)
            if vn<0.:
                tangent=relative-vn*normal
                speed=wp.length(tangent)
                factor=wp.max(0.,1.+friction*vn/wp.max(speed,1.e-12))
                velocities[i]=body_velocity+tangent*factor
            grad=gradients[i]
            gradients[i]=.5*(grad-wp.transpose(grad))
