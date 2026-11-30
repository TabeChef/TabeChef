"""USD transforms and fluid-surface samples used by the soup stages."""

import numpy as np
from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt
from scipy.spatial import cKDTree
from envs.liquid_service_scene import KETTLE_CAVITY, KETTLE_CENTER, KETTLE_LIP_SLOPE, KETTLE_OUTLET, spout_lip_distance, spout_profile
from envs.liquid_surface import liquid_surface
from envs.liquid_service_motion import RECEIVERS, receiver_contains


def _usd_matrix(pose):
    matrix = np.eye(4)
    matrix[:3, :3] = pose.rotation.as_matrix().T
    matrix[3, :3] = pose.position
    return Gf.Matrix4d(matrix.tolist())


def _surface_mesh(stage, task, color):
    surface = UsdGeom.Mesh.Define(stage, "/World/LiquidSurface")
    surface.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    surface.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    material = UsdShade.Material.Define(stage, "/World/LiquidMaterial")
    shader = UsdShade.Shader.Define(stage, "/World/LiquidMaterial/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.16)
    shader.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(1.33)
    if task == "pour_tea":
        shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(0.61)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(surface.GetPrim()).Bind(material)
    return (surface.CreatePointsAttr(), surface.CreateFaceVertexIndicesAttr(),
            surface.CreateFaceVertexCountsAttr(), surface.CreateNormalsAttr())


def _clip_spout_surface(vertices, positions, kettle, nearest):
    rotation = kettle.rotation.inv()
    particles = rotation.apply(positions - kettle.position)
    center, rx, ry = spout_profile(particles[:, 2])
    radial = ((particles[:, 0] - center) / rx) ** 2 + (particles[:, 1] / ry) ** 2
    in_spout = (particles[:, 2] >= .094) & (spout_lip_distance(particles) <= 0.) & (radial <= 1.)
    local = rotation.apply(vertices - kettle.position)
    clip = in_spout[nearest] & (spout_lip_distance(local) <= 0.) & (local[:, 2] >= .094)
    local = local[clip]
    center, rx, ry = spout_profile(local[:, 2])
    dx = local[:, 0] - center
    radial = np.hypot(dx / (rx - .0004), local[:, 1] / (ry - .0004))
    scale = 1 / np.maximum(1., radial)
    local[:, 0] = center + dx * scale
    local[:, 1] *= scale
    vertices[clip] = kettle.apply(local)


def _stream_motion(positions, previous, kettle, spacing):
    if previous is None or kettle is None:
        return None
    _, radius, _ = spout_profile(KETTLE_OUTLET[2])
    local_tip = KETTLE_OUTLET - [radius, 0., KETTLE_LIP_SLOPE * radius]
    tip = kettle.apply(local_tip)
    cup, heights, _ = RECEIVERS["pour_tea"]
    above_cup = positions[:, 2] > cup[2] + heights[-1]
    near_tip = np.linalg.norm(positions[:, :2] - tip[:2], axis=1) < .036
    motion = previous - positions
    ids = np.flatnonzero(above_cup & near_tip & (positions[:, 2] < tip[2] + spacing)
                         & (motion[:, 2] > 0.6 * spacing))
    path = motion[ids]
    length = np.linalg.norm(path, axis=1)
    path = path * np.minimum(.95, 3.5 * spacing / np.maximum(length, 1e-9))[:, None]
    return ids, path


def _visible_water(positions, kettle, spacing):
    local = kettle.rotation.inv().apply(positions - kettle.position)
    z = local[:, 2]
    radius = np.interp(z, KETTLE_CAVITY[:, 0], KETTLE_CAVITY[:, 1])
    in_body = ((z >= .004 - .0002) & (z <= .135 + .0002)
               & (np.linalg.norm(local[:, :2] - KETTLE_CENTER, axis=1) <= radius + .0002))
    center, rx, ry = spout_profile(z)
    lateral = np.hypot((local[:, 0] - center) / rx, local[:, 1] / ry)
    lip = spout_lip_distance(local)
    behind_tip = (z >= .053 - .0002) & (lip < -spacing / 2) & (lateral <= 1.035)
    # The vessel is opaque. Reconstruct the outflow and the small exposed
    # meniscus at its mouth without thickening the hidden reservoir.
    return ~(in_body | behind_tip)


def _surface_sample(surface, positions, spacing, frame, task, kettle=None, previous=None):
    water = task == "pour_tea"
    if water and kettle is not None:
        visible = _visible_water(positions, kettle, spacing)
        if previous is not None:
            previous = previous[visible]
        positions = positions[visible]
    vertices, faces, normals = liquid_surface(
        positions, spacing, smooth_radius=.67 if water else .60,
        density_fraction=.15 if water else .18,
        stream_motion=_stream_motion(positions, previous, kettle, spacing) if water else None,
    )
    within_receiver = receiver_contains(task, positions)
    nearest = None
    if len(vertices) and (within_receiver.any() or kettle is not None):
        _, nearest = cKDTree(positions).query(vertices)
    if nearest is not None and within_receiver.any():
        center, heights, radii = RECEIVERS[task]
        clip = within_receiver[nearest] & (vertices[:, 2] < center[2] + heights[-1])
        local = vertices[clip] - center
        local[:, 2] = np.maximum(local[:, 2], heights[0] + .0004)
        radius = np.interp(local[:, 2], heights, radii) - .0004
        offset = np.maximum(np.linalg.norm(local[:, :2], axis=1), 1e-10)
        local[:, :2] *= np.minimum(1., radius / offset)[:, None]
        vertices[clip] = center + local
    if nearest is not None and kettle is not None:
        _clip_spout_surface(vertices, positions, kettle, nearest)
    values = (Vt.Vec3fArray.FromNumpy(vertices), Vt.IntArray.FromNumpy(faces.ravel()),
              Vt.IntArray.FromNumpy(np.full(len(faces), 3, np.int32)), Vt.Vec3fArray.FromNumpy(normals))
    for attr, value in zip(surface, values):
        attr.Set(value, frame)
        if frame == 0:
            attr.Set(value)
