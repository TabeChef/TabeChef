"""Separate authored contact geometry from visible sensor surfaces in USD."""

from __future__ import annotations

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics


def geometry_prims(root, *, purpose: str):
    """Select enabled colliders, or visible default/render surfaces, exactly once."""
    if purpose not in {"collision", "sensor"}:
        raise ValueError(f"Unknown geometry purpose: {purpose}")
    for prim in Usd.PrimRange(root):
        if not prim.IsA(UsdGeom.Gprim):
            continue
        if purpose == "collision":
            collision = UsdPhysics.CollisionAPI(prim)
            if not collision or not collision.GetCollisionEnabledAttr().Get():
                continue
        else:
            imageable = UsdGeom.Imageable(prim)
            if imageable.ComputePurpose() not in {"default", "render"}:
                continue
            if imageable.ComputeVisibility() == UsdGeom.Tokens.invisible:
                continue
        yield prim


def _triangulate(prim):
    if prim.IsA(UsdGeom.Mesh):
        mesh = UsdGeom.Mesh(prim)
        vertices = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
        indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int32)
        counts = mesh.GetFaceVertexCountsAttr().Get()
        triangles, offset = [], 0
        for count in counts:
            polygon = indices[offset : offset + count]
            triangles.extend(
                (polygon[0], polygon[i], polygon[i + 1]) for i in range(1, count - 1)
            )
            offset += count
        faces = np.asarray(triangles, dtype=np.int32).reshape(-1, 3)
        if mesh.GetOrientationAttr().Get() == UsdGeom.Tokens.leftHanded:
            faces = faces[:, ::-1]
        return vertices, faces
    # Only tessellate for planning/ray sampling. The physics importer keeps the
    # authored analytic primitive (notably the billiard ball's exact sphere).
    import trimesh

    if prim.IsA(UsdGeom.Sphere):
        mesh = trimesh.creation.icosphere(
            subdivisions=3, radius=UsdGeom.Sphere(prim).GetRadiusAttr().Get()
        )
    elif prim.IsA(UsdGeom.Cube):
        mesh = trimesh.creation.box(
            extents=[UsdGeom.Cube(prim).GetSizeAttr().Get()] * 3
        )
    elif prim.IsA(UsdGeom.Cylinder):
        cylinder = UsdGeom.Cylinder(prim)
        mesh = trimesh.creation.cylinder(
            radius=cylinder.GetRadiusAttr().Get(),
            height=cylinder.GetHeightAttr().Get(),
            sections=64,
        )
        # Trimesh creates cylinders along Z; USD permits X, Y or Z. These
        # proper rotations preserve triangle winding and outward normals.
        rotations = {
            "X": ((0, 0, 1), (0, 1, 0), (-1, 0, 0)),
            "Y": ((1, 0, 0), (0, 0, 1), (0, -1, 0)),
            "Z": ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
        }
        axis = cylinder.GetAxisAttr().Get()
        if axis not in rotations:
            raise ValueError(f"Invalid Cylinder axis {axis!r}: {prim.GetPath()}")
        transform = np.eye(4)
        transform[:3, :3] = rotations[axis]
        mesh.apply_transform(transform)
    else:
        raise ValueError(f"Unsupported {prim.GetTypeName()} geometry: {prim.GetPath()}")
    return np.asarray(mesh.vertices), np.asarray(mesh.faces, dtype=np.int32)


def extract_geometry(root, *, purpose: str):
    """Return triangles in root-local coordinates, including authored child transforms."""
    if not root or not root.IsValid():
        raise ValueError("Cannot extract geometry from an invalid USD prim")
    cache = UsdGeom.XformCache()
    inverse = cache.GetLocalToWorldTransform(root).GetInverse()
    vertices, triangles, base = [], [], 0
    for prim in geometry_prims(root, purpose=purpose):
        points, faces = _triangulate(prim)
        transform = np.asarray(cache.GetLocalToWorldTransform(prim) * inverse)
        points = points @ transform[:3, :3] + transform[3, :3]
        # Reflections reverse the winding used by signed ray queries.
        if np.linalg.det(transform[:3, :3]) < 0:
            faces = faces[:, ::-1]
        if not np.isfinite(points).all():
            raise ValueError(f"Non-finite geometry: {prim.GetPath()}")
        vertices.append(points)
        triangles.append(faces + base)
        base += len(points)
    if not vertices:
        raise ValueError(f"No {purpose} geometry found below {root.GetPath()}")
    return np.concatenate(vertices), np.concatenate(triangles)
