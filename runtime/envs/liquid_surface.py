"""Reconstruct a display surface from simulated liquid samples."""

import numpy as np
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes


def liquid_surface(points, spacing, *, smooth_radius=.6, density_fraction=.18, stream_motion=None):
    """Splat particles to a smoothed density field and extract its isosurface."""
    if not len(points):
        return _empty_mesh()
    voxel = spacing / 3
    padding = 2 * spacing
    low = points.min(0) - padding
    extent = points.max(0) + padding - low
    size = np.ceil(extent / voxel).astype(int) + 1
    while np.prod(size, dtype=float) > 4_000_000:
        voxel *= 1.25
        size = np.ceil(extent / voxel).astype(int) + 1
    grid = np.zeros(size, np.float32)
    indices = np.floor((points - low) / voxel).astype(int)
    np.add.at(grid, tuple(indices.T), 1.)
    if stream_motion is not None:
        ids, displacement = stream_motion
        np.add.at(grid, tuple(indices[ids].T), -1.)
        # Distribute each moving sample's contribution along its measured
        # path, preserving its total weight in the reconstruction.
        for fraction in np.linspace(0., 1., 7):
            sample = points[ids] + fraction * displacement
            indices = np.floor((sample - low) / voxel).astype(int)
            indices = np.clip(indices, 0, size - 1)
            np.add.at(grid, tuple(indices.T), 1. / 7.)
    field = gaussian_filter(grid, sigma=spacing * smooth_radius / voxel)
    level = density_fraction * (voxel / spacing) ** 3
    if field.max() <= level:
        return _empty_mesh()
    vertices, faces, normals, _ = marching_cubes(field, level=level, spacing=(voxel,) * 3)
    return ((vertices + low).astype(np.float32), np.ascontiguousarray(faces[:, ::-1], dtype=np.int32),
            np.ascontiguousarray(normals, dtype=np.float32))


def _empty_mesh():
    vertices = np.empty((0, 3), np.float32)
    return vertices, np.empty((0, 3), np.int32), vertices.copy()
