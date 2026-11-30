"""Compose a mounted Franka and Xense gripper over a liquid-service USD scene."""

import os

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade
from scipy.spatial.transform import Rotation



from .workspace import ASSETS, EMBODIMENT, WORKSPACE
from envs.franka_home import ARM_HOME_RAD, FINGER_HOME_M
from envs.scene_view import (
    KITCHEN_DOME_COLOR, KITCHEN_DOME_INTENSITY, KITCHEN_EYE, KITCHEN_FOCAL_LENGTH, KITCHEN_LOOK_AT,
)
from .liquid_service_scene import Asset, Pose
from .usd_replay import _usd_matrix, _visual_reference


EYE = KITCHEN_EYE
LOOK_AT = KITCHEN_LOOK_AT


def _home_link_poses(device="cpu"):
    import newton

    home = {f"panda_joint{i}": target for i, target in enumerate(ARM_HOME_RAD, 1)}
    home.update(panda_finger_joint1=FINGER_HOME_M, panda_finger_joint2=FINGER_HOME_M)
    builder = newton.ModelBuilder()
    builder.add_usd(str(EMBODIMENT), load_visual_shapes=False)
    model = builder.finalize(device=device)
    q = model.joint_q.numpy()
    for label, slot in zip(model.joint_label, model.joint_q_start.numpy()):
        name = label.rsplit("/", 1)[-1]
        if name in home:
            q[slot] = home[name]
    model.joint_q.assign(q)
    state = model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state)
    return dict(zip(model.body_label, state.body_q.numpy()))


def _add_stand(stage, table, mount):
    height = table.table_height_m + mount[2]
    stand = UsdGeom.Cube.Define(stage, "/World/RobotStand")
    stand.CreateSizeAttr(1.)
    stand.AddTranslateOp().Set(Gf.Vec3d(*mount[:2], -table.table_height_m + height / 2))
    stand.AddScaleOp().Set(Gf.Vec3f(*table.robot_stand_size_xy, height))
    material = UsdShade.Material.Define(stage, "/World/RobotStandMaterial")
    shader = UsdShade.Shader.Define(stage, "/World/RobotStandMaterial/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.16, .18, .20))
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(stand.GetPrim()).Bind(material)


def compose(source_path, output_path, *, device="cpu"):
    source = Usd.Stage.Open(str(source_path))
    stage = Usd.Stage.CreateNew(str(output_path))
    stage.GetRootLayer().subLayerPaths = [os.path.relpath(source_path, output_path.parent)]
    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    stage.SetTimeCodesPerSecond(source.GetTimeCodesPerSecond())
    stage.SetFramesPerSecond(source.GetFramesPerSecond())
    stage.SetStartTimeCode(source.GetStartTimeCode())
    stage.SetEndTimeCode(source.GetEndTimeCode())

    table = WORKSPACE
    mount = table.robot_base_position
    kitchen = Asset(ASSETS / table.background_usd, table.background_position)
    background = _visual_reference(stage, "KitchenBackground", kitchen, output_path.parent)
    kitchen_pose = Pose(np.asarray(kitchen.position), Rotation.from_quat(table.background_rotation_xyzw))
    background.Set(_usd_matrix(kitchen_pose))
    UsdGeom.Xformable(background.GetAttr().GetPrim()).AddScaleOp().Set(Gf.Vec3f(*table.background_scale))

    root = _visual_reference(stage, "Franka", Asset(EMBODIMENT, mount), output_path.parent)
    root.Set(_usd_matrix(Pose.at(mount)))
    link_poses = _home_link_poses(device)
    for path, transform in sorted(link_poses.items(), key=lambda item: item[0].count("/")):
        prim = stage.GetPrimAtPath("/World/Franka/Source" + path.removeprefix("/panda"))
        parent = UsdGeom.XformCache().GetLocalToWorldTransform(prim.GetParent())
        link = Pose(transform[:3] + np.asarray(mount), Rotation.from_quat(transform[3:]))
        UsdGeom.Xformable(prim).MakeMatrixXform().Set(_usd_matrix(link) * parent.GetInverse())
    _add_stand(stage, table, mount)

    old_dome = stage.GetPrimAtPath("/World/DomeLight")
    if old_dome:
        old_dome.SetActive(False)
    dome = UsdLux.DomeLight.Define(stage, "/World/Light")
    dome.CreateIntensityAttr(KITCHEN_DOME_INTENSITY)
    dome.CreateColorAttr(Gf.Vec3f(*KITCHEN_DOME_COLOR))

    camera = UsdGeom.Camera.Define(stage, "/World/WorkspaceCamera")
    view = Gf.Matrix4d(1.).SetLookAt(Gf.Vec3d(*EYE), Gf.Vec3d(*LOOK_AT), Gf.Vec3d(0., 0., 1.))
    camera.AddTransformOp().Set(view.GetInverse())
    camera.CreateFocalLengthAttr(KITCHEN_FOCAL_LENGTH)
    stage.GetRootLayer().Save()
    return stage


def record_arm(stage, labels, frames):
    """Author each recorded world-space robot body in its USD parent's frame."""
    robot_paths = {label: i for i, label in enumerate(labels) if label.startswith("/panda/")}
    cache = UsdGeom.XformCache()
    entries = []
    for label, index in robot_paths.items():
        path = "/World/Franka/Source" + label.removeprefix("/panda")
        prim = stage.GetPrimAtPath(path)
        parent = robot_paths.get(label.rsplit("/", 1)[0])
        fixed_parent = cache.GetLocalToWorldTransform(prim.GetParent()).GetInverse() if parent is None else None
        op = UsdGeom.Xformable(prim).GetOrderedXformOps()[0]
        entries.append((index, op, parent, fixed_parent))
    for frame, rows in enumerate(frames):
        matrices = {i: _usd_matrix(Pose(rows[i, :3], Rotation.from_quat(rows[i, 3:])))
                    for i, _, _, _ in entries}
        for index, op, parent, fixed_parent in entries:
            inverse = fixed_parent if parent is None else matrices[parent].GetInverse()
            local = matrices[index] * inverse
            op.Set(local, frame)
            if frame == 0:
                op.Set(local)
    stage.GetRootLayer().Save()
