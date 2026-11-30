"""Process-local Newton MPM contact precision for the thin dining blade.

The pinned backend averages normals within 1 mm of the closest surface point.
That radius includes the opposite face of this blade's rounded thin edge.
Canonical jam collection uses a dedicated process; installed Newton files and
other running processes are unchanged. Configure before compiling MPM kernels.
"""
import importlib.metadata
import warp as wp

NORMAL_RADIUS_M=5.e-5


def configure_jam_contact_precision():
    from newton._src.solvers.implicit_mpm import rasterized_collisions as contact
    previous=float(contact._CLOSEST_POINT_NORMAL_EPSILON)
    if abs(previous-.001)>1e-10 and abs(previous-NORMAL_RADIUS_M)>1e-10:
        raise RuntimeError(f'Unexpected Newton contact normal radius: {previous}; review the jam adapter')
    contact._CLOSEST_POINT_NORMAL_EPSILON=wp.constant(NORMAL_RADIUS_M)
    return dict(normal_radius_m=NORMAL_RADIUS_M,upstream_default_m=.001,
        newton_version=importlib.metadata.version('newton'),
        adapter='process-local thin-blade precision; configure before MPM compilation')
