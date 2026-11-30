"""Prescribe the liquid solver wall velocities from tracked rigid meshes."""

import warp as wp


@wp.kernel
def _surface_motion(before:wp.array[wp.vec3],after:wp.array[wp.vec3],points:wp.array[wp.vec3],
                    tick:wp.array[int],steps:wp.array[int]):
    i=wp.tid();u=wp.min(float(tick[0]+1)/float(steps[0]),1.)
    points[i]=wp.lerp(before[i],after[i],u)
