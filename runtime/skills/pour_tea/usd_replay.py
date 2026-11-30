"""Build USD tabletop previews using the same Warp fluid kernels as the coffee task."""

import os

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade, Vt
from scipy.spatial import cKDTree


from .liquid_service_scene import (
    KETTLE_CAVITY, KETTLE_CENTER, KETTLE_LIP_SLOPE, KETTLE_OUTLET, RICE_POSITION, TABLE, TABLE_POSITION,
    Asset, Pose,
    spout_lip_distance, spout_profile,
)
from envs.liquid_surface import liquid_surface
from .liquid_service_motion import RECEIVERS, receiver_contains


DT = 1 / 600
FPS = 30


def _usd_matrix(pose):
    matrix = np.eye(4)
    matrix[:3, :3] = pose.rotation.as_matrix().T
    matrix[3, :3] = pose.position
    return Gf.Matrix4d(matrix.tolist())


def _visual_reference(stage, name, asset, directory):
    root = UsdGeom.Xform.Define(stage, f"/World/{name}")
    stage_source = asset.open()
    ref = stage.DefinePrim(f"/World/{name}/Source")
    ref.GetReferences().AddReference(os.path.relpath(asset.path, directory),
                                    stage_source.GetDefaultPrim().GetPath())
    for prim in Usd.PrimRange(ref):
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(False)
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)
        if prim.IsA(UsdPhysics.Joint):
            UsdPhysics.Joint(prim).CreateJointEnabledAttr(False)
    return root.AddTransformOp()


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


def _surface_sample(surface, positions, spacing, frame, task, kettle=None, previous=None, receiver_center=None):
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
    within_receiver = receiver_contains(task, positions, receiver_center)
    nearest = None
    if len(vertices) and (within_receiver.any() or kettle is not None):
        _, nearest = cKDTree(positions).query(vertices)
    if nearest is not None and within_receiver.any():
        nominal, heights, radii = RECEIVERS[task]
        center = nominal if receiver_center is None else receiver_center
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


def _make_preview(output, task, assets, liquid, frames, *, receiver_center=None):
    stage = Usd.Stage.CreateNew(str(output.resolve()))
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    stage.SetTimeCodesPerSecond(FPS)
    stage.SetFramesPerSecond(FPS)
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(len(frames) - 1)
    ops = {name: _visual_reference(stage, name, asset, output.parent)
           for name, asset in assets.items()}
    table = _visual_reference(stage, "table", Asset(TABLE, TABLE_POSITION), output.parent)
    table.Set(_usd_matrix(Pose.at(TABLE_POSITION)))
    for name, asset in assets.items():
        ops[name].Set(_usd_matrix(asset.pose()))

    lid_op = None
    if task == "scoop_soup":
        lid = UsdGeom.Xformable(stage.GetPrimAtPath("/World/cooker/Source/part_04"))
        lid_source = lid.GetLocalTransformation()
        lid_op = lid.MakeMatrixXform()
        lid_op.Set(lid_source)

    points = UsdGeom.Points.Define(stage, "/World/Liquid")
    points.CreatePurposeAttr(UsdGeom.Tokens.guide)
    points.MakeInvisible()
    points.CreateDisplayColorPrimvar(UsdGeom.Tokens.constant).Set([Gf.Vec3f(*liquid.color)])
    points.GetPrim().CreateAttribute("liquid:xsph", Sdf.ValueTypeNames.Float).Set(liquid.viscosity)
    points.CreateWidthsAttr([liquid.spacing * 1.08])
    points.SetWidthsInterpolation(UsdGeom.Tokens.constant)
    coordinates = points.CreatePointsAttr()
    bounds = points.CreateExtentAttr()
    surface = _surface_mesh(stage, task, liquid.color)
    particle_radius = liquid.spacing * .54
    for frame, (positions, poses) in enumerate(frames):
        for name, pose in poses.items():
            if name == "lid":
                relative_pose = pose.translated(pose.position - RICE_POSITION)
                op, matrix = lid_op, lid_source * _usd_matrix(relative_pose)
            else:
                op, matrix = ops[name], _usd_matrix(pose)
            op.Set(matrix, frame)
            if frame == 0:
                op.Set(matrix)
        extent = Vt.Vec3fArray([
            Gf.Vec3f(*(positions.min(0) - particle_radius).tolist()),
            Gf.Vec3f(*(positions.max(0) + particle_radius).tolist()),
        ])
        for attr, value in ((coordinates, Vt.Vec3fArray.FromNumpy(positions)), (bounds, extent)):
            attr.Set(value, frame)
            if frame == 0:
                attr.Set(value)
        previous = frames[frame - 1][0] if frame else None
        kettle = poses.get("kettle") if task == "pour_tea" else None
        if task == "pour_tea" and kettle is None:
            kettle = assets["kettle"].pose()
        _surface_sample(surface, positions, liquid.spacing, frame, task, kettle, previous, receiver_center)

    eye = Gf.Vec3d(.02, -.70, .73) if task == "scoop_soup" else Gf.Vec3d(.03, -.66, .51)
    target = Gf.Vec3d(.55, -.08, .125) if task == "scoop_soup" else Gf.Vec3d(.52, 0., .14)
    view = Gf.Matrix4d(1.).SetLookAt(eye, target, Gf.Vec3d(0, 0, 1))
    camera = UsdGeom.Camera.Define(stage, "/World/Camera")
    camera.AddTransformOp().Set(view.GetInverse())
    camera.CreateFocalLengthAttr(32.)
    dome = UsdLux.DomeLight.Define(stage, "/World/DomeLight")
    dome.CreateIntensityAttr(500.)
    stage.GetRootLayer().Save()


def _outlet_crossings(frames, spacing):
    """Trace each recorded particle over the measured plane of the mouth."""
    crossed = np.zeros(len(frames[0][0]), dtype=bool)
    old_points, old_distance = None, None
    for points, poses in frames:
        if "kettle" not in poses:
            continue
        kettle = poses["kettle"]
        local = kettle.rotation.inv().apply(points - kettle.position)
        distance = spout_lip_distance(local)
        if old_distance is not None:
            outgoing = np.flatnonzero((old_distance <= 0.) & (distance > 0.) & ~crossed)
            start = old_distance[outgoing]
            fraction = -start / (distance[outgoing] - start)
            samples = old_points[outgoing] + fraction[:, None] * (local[outgoing] - old_points[outgoing])
            _, rx, ry = spout_profile(samples[:, 2])
            fits = (np.hypot((samples[:, 0] - KETTLE_OUTLET[0]) / (rx + spacing / 2),
                             samples[:, 1] / (ry + spacing / 2)) <= 1.)
            crossed[outgoing[fits]] = True
        old_points, old_distance = local, distance
    captured = receiver_contains("pour_tea", frames[-1][0])
    return {"mouth_crossings": int(crossed.sum()), "captured_particles": int(captured.sum()),
            "captured_with_observed_mouth_crossing": int((captured & crossed).sum())}
