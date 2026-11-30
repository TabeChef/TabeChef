"""Editable banana-scene layout, local task points and independent rigid assets.

The editor USD supplies poses only. Runtime wrappers retain source meshes and
mass/material priors while exposing each banana segment as its own rigid body.
No weld, attachment, cutting trigger or robot controller is created here.
"""

from pathlib import Path
import hashlib
import json
import os
from uuid import uuid4

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

from .utils.transforms import Pose

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "assets/assemblies/BananaPreparation/runtime"
POINTS = ROOT / "config/banana_pick_cut_points.json"
OBJECTS = ROOT / "assets/objects/daily_tasks"
# The serving workflow uses the mutable four-chunk task_3 sources. Cutting
# keeps its eight welded pieces and original fixtures in versioned layers.
CUTTABLE_LAYOUT = ROOT / "assets/scenes/daily_tasks/task_3_cuttable_v1.usda"
LAYOUT = ROOT / "assets/scenes/daily_tasks/banana_pick_cut_kitchen.usda"
PORTABLE_LAYOUT = ROOT / "assets/scenes/daily_tasks/banana_kitchen.usda"
PROP_PATHS = {
    "knife": "Knife/body",
    **{f"banana_piece_{i}": f"Banana/Piece_{i}" for i in range(8)},
    "cutting_board": "CuttingBoard",
    "knife_rack": "KnifeRack",
    "bowl_container": "BowlContainer",
    "bowl": "Bowl/body",
    "eraser": "Eraser/body",
}


def _pose(matrix):
    matrix = np.asarray(matrix, dtype=float)
    if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
            or not np.allclose(matrix[3], [0, 0, 0, 1])
            or not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(matrix[:3, :3]), 1, atol=1e-5)):
        raise ValueError("Task bodies and points must have finite rigid transforms; scale source geometry instead")
    return Pose.from_matrix(matrix)


def load_layout(scene_usd=None):
    """Read actual editor poses as ``Pose`` (wxyz), without changing the USD.

    Returns ``poses`` (actor name -> world Pose), ``banana_pose``, ``seams``
    (world anchors and normals), and any local USD ``TaskMarkers`` overrides.
    ``scene_usd`` may be the kitchen edit layer or the original task_3 scene.
    With no argument, use the repository task layout. Mutable GUI edits are
    used only when explicitly selected. Missing paths always fail.
    """
    if scene_usd is None:
        scene_usd = LAYOUT
    scene_usd = Path(scene_usd).expanduser().resolve()
    if not scene_usd.is_file():
        raise FileNotFoundError(scene_usd)
    stage = Usd.Stage.Open(str(scene_usd))
    prefix = "/World/BananaPreparation" if stage.GetPrimAtPath("/World/BananaPreparation") else "/World"
    cache = UsdGeom.XformCache()
    root_prim = stage.GetPrimAtPath(prefix)
    root_pose = _pose(np.asarray(cache.GetLocalToWorldTransform(root_prim)).T)
    poses = {}
    for name, relative in PROP_PATHS.items():
        prim = stage.GetPrimAtPath(prefix + "/" + relative)
        if not prim or not prim.IsActive():
            raise ValueError(f"Missing active scene actor: {prefix}/{relative}")
        poses[name] = _pose(np.asarray(cache.GetLocalToWorldTransform(prim)).T)
    banana = stage.GetPrimAtPath(prefix + "/Banana")
    banana_pose = _pose(np.asarray(cache.GetLocalToWorldTransform(banana)).T)
    specs = json.loads((OBJECTS / "TacMindBanana/asset_spec_cuttable_v1.json").read_text())
    seams = []
    for spec in specs["seams"]:
        joint_path = prefix + "/Banana/Seams/" + spec["id"]
        joint = UsdPhysics.FixedJoint(stage.GetPrimAtPath(joint_path))
        if not joint:
            raise ValueError(f"Missing source seam: {joint_path}")
        ends = []
        for number in (0, 1):
            targets = getattr(joint, f"GetBody{number}Rel")().GetTargets()
            body = stage.GetPrimAtPath(targets[0]) if targets else None
            if not body:
                raise ValueError(f"Unresolved seam endpoint: {joint_path}")
            anchor = getattr(joint, f"GetLocalPos{number}Attr")().Get()
            ends.append(np.asarray(cache.GetLocalToWorldTransform(body).Transform(Gf.Vec3d(anchor))))
        anchor_world = np.mean(ends, axis=0)
        normal = banana_pose.R @ np.asarray(spec["plane_normal_asset"], dtype=float)
        seams.append(dict(id=spec["id"], index=len(seams), bodies=spec["bodies"],
            anchor_banana_m=spec["anchor_local_m"], anchor_world_m=anchor_world.tolist(),
            normal_world=normal.tolist(), endpoint_error_m=float(np.linalg.norm(ends[1] - ends[0]))))

    markers = {}
    for key, parent, relative in (
        ("grasp_pose_knife", "Knife/body", "TaskMarkers/GripFrame"),
        ("blade_pose_knife", "Knife/body", "TaskMarkers/BladeFrame"),
        ("cut_pose_banana", "Banana", "TaskMarkers/CutFrame"),
    ):
        owner = stage.GetPrimAtPath(prefix + "/" + parent)
        marker = stage.GetPrimAtPath(str(owner.GetPath()) + "/" + relative)
        if marker and marker.IsActive():
            local = (cache.GetLocalToWorldTransform(marker)
                     * cache.GetLocalToWorldTransform(owner).GetInverse())
            markers[key] = _pose(np.asarray(local).T)
    embedded = root_prim.GetAttribute("newtonbench:pointsConfig").Get()
    return dict(scene_usd=str(scene_usd), root_path=prefix, root_pose=root_pose, poses=poses,
                banana_pose=banana_pose, seams=seams, markers=markers,
                points_document=json.loads(embedded) if embedded else None)


def _restore_material_bindings(stage, body, source_stage, source_prim, source):
    """Remap material targets outside a referenced body to local materials.

    A subprim reference intentionally excludes sibling materials. Rebinding an
    ancestor alone cannot replace the original stronger per-collider bindings.
    Read from the complete source stage and override every affected relation,
    preserving the material itself by reference rather than flattening meshes.
    """
    source_root = source_stage.GetPrimAtPath(source_prim)
    root_path = source_root.GetPath()
    materials = {}

    def local_material(material_path):
        if material_path.HasPrefix(root_path):
            return UsdShade.Material(stage.GetPrimAtPath(
                material_path.ReplacePrefix(root_path, body.GetPath())))
        if material_path not in materials:
            source_material = source_stage.GetPrimAtPath(material_path)
            if not source_material or not source_material.IsA(UsdShade.Material):
                raise ValueError(f"Unresolved source material: {source}:{material_path}")
            path = body.GetPath().AppendPath("RuntimeMaterials/" + f"m{len(materials)}_" + source_material.GetName())
            material = UsdShade.Material.Define(stage, path)
            material.GetPrim().GetReferences().AddReference(os.path.relpath(source, RUNTIME), str(material_path))
            materials[material_path] = material
        return materials[material_path]

    for original in Usd.PrimRange(source_root):
        target_path = original.GetPath().ReplacePrefix(root_path, body.GetPath())
        target = stage.GetPrimAtPath(target_path)
        for relationship in original.GetRelationships():
            if not relationship.GetName().startswith("material:binding"):
                continue
            targets = relationship.GetTargets()
            if len(targets) != 1 or targets[0].HasPrefix(root_path):
                continue
            material = source_stage.GetPrimAtPath(targets[0])
            if material and material.IsA(UsdShade.Material):
                target.CreateRelationship(relationship.GetName()).SetTargets([
                    local_material(targets[0]).GetPath()
                ])
        if original.HasAPI(UsdPhysics.CollisionAPI):
            material, _ = UsdShade.MaterialBindingAPI(original).ComputeBoundMaterial(materialPurpose="physics")
            if material and material.GetPrim().HasAPI(UsdPhysics.MaterialAPI):
                UsdShade.MaterialBindingAPI.Apply(target).Bind(
                    local_material(material.GetPath()), materialPurpose="physics"
                )


def _write_wrapper(name, source, source_prim):
    """Reference a body subtree and remove its original placement transform."""
    RUNTIME.mkdir(parents=True, exist_ok=True)
    destination = RUNTIME / f"{name}.usda"
    pending = RUNTIME / f"{name}.pending.usda"
    pending.unlink(missing_ok=True)
    stage = Usd.Stage.CreateNew(str(pending))
    UsdGeom.SetStageUpAxis(stage, "Z")
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    body = UsdGeom.Xform.Define(stage, "/Body")
    body.GetPrim().GetReferences().AddReference(os.path.relpath(source, RUNTIME), source_prim)
    body.ClearXformOpOrder()
    stage.SetDefaultPrim(body.GetPrim())
    UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
    _restore_material_bindings(stage, body, Usd.Stage.Open(str(source)), source_prim, source)
    if any(p.IsA(UsdPhysics.Joint) or p.HasAPI(UsdPhysics.ArticulationRootAPI) for p in stage.Traverse()):
        raise ValueError(f"Runtime body retained source articulation/joints: {name}")
    stage.GetRootLayer().Save()
    stage = None
    # Preserve mtimes when already generated to avoid needless USD reloads.
    if destination.exists() and destination.read_bytes() == pending.read_bytes():
        pending.unlink()
    else:
        pending.replace(destination)
    return destination


def prepare_runtime_assets():
    """Generate independent knife/banana wrappers; do not rewrite source assets."""
    paths = {}
    for i in range(8):
        name = f"banana_piece_{i}"
        paths[name] = _write_wrapper(name, OBJECTS / "TacMindBanana/object_cuttable_v1.usda",
            f"/Asset/Piece_{i}")
    paths["knife"] = _write_wrapper("knife", OBJECTS / "TacMindKnife/object_cuttable_v1.usda",
        "/Asset/body")
    for name, asset in (("bowl", "Bowl"), ("eraser", "Eraser")):
        paths[name] = _write_wrapper(name, OBJECTS / asset / "object.usda", "/Asset/body")
    return paths


def _knife_grip_variant(base_path, points):
    """Return an immutable grip-collar variant for this annotated grasp frame.

    The collar is the same rendered/colliding Cube as in the base wrapper.
    Only its local transform changes. The Y axis of the annotated gripper
    center is the jaw-closing direction, so the 28 mm dimension follows it.
    """
    if points.get("knife_geometry") == "contoured_handle18":
        manifest = RUNTIME / "real_handle18_v2/preparation.json"
        if not manifest.is_file():
            raise FileNotFoundError("Prepare the contoured knife with scripts/prepare_knife_real_geometry.py")
        name = Path(json.loads(manifest.read_text())["knife_usd"]).name
        path = manifest.parent / name
        if not path.is_file():
            raise FileNotFoundError(path)
        return path
    if points.get("knife_geometry") == "source_mesh":
        # Preserve historical recordings while removing both artificial grip
        # primitives from new episodes. The source knife collision mesh remains.
        destination = RUNTIME / "knife_source_mesh_v1.usda"
        if not destination.exists():
            pending = RUNTIME / f".knife_source_mesh.{uuid4().hex}.pending.usda"
            stage = Usd.Stage.CreateNew(str(pending))
            UsdGeom.SetStageUpAxis(stage, "Z")
            UsdGeom.SetStageMetersPerUnit(stage, 1)
            body = UsdGeom.Xform.Define(stage, "/Body")
            body.GetPrim().GetReferences().AddReference(os.path.relpath(base_path, RUNTIME))
            stage.SetDefaultPrim(body.GetPrim())
            for name in ("GripSleeve", "HandleGrip"):
                stage.OverridePrim("/Body/" + name).SetActive(False)
            stage.GetRootLayer().Save()
            stage = None
            try:
                os.link(pending, destination)
            except FileExistsError:
                pass
            finally:
                pending.unlink(missing_ok=True)
        return destination
    if not points.get("grip_sleeve_follows_marker", False):
        return base_path
    pose = points["grasp_pose_knife"]
    size = np.array([0.016, 0.028, 0.012])
    matrix = pose.to_transformation_matrix().copy()
    matrix[:3, :3] = matrix[:3, :3] @ np.diag(size)
    payload = dict(version=1, grasp_matrix=pose.to_transformation_matrix().round(12).tolist(), size_m=size.tolist())
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:20]
    destination = RUNTIME / f"knife_grip_{digest}.usda"
    if destination.exists():
        return destination
    pending = RUNTIME / f".knife_grip_{digest}.{uuid4().hex}.pending.usda"
    stage = Usd.Stage.CreateNew(str(pending))
    try:
        UsdGeom.SetStageUpAxis(stage, "Z")
        UsdGeom.SetStageMetersPerUnit(stage, 1)
        body = UsdGeom.Xform.Define(stage, "/Body")
        body.GetPrim().GetReferences().AddReference(os.path.relpath(base_path, RUNTIME))
        stage.SetDefaultPrim(body.GetPrim())
        cube = UsdGeom.Cube(stage.GetPrimAtPath("/Body/GripSleeve"))
        if not cube or not cube.GetPrim().HasAPI(UsdPhysics.CollisionAPI):
            raise ValueError("Knife grip variant requires the original colliding GripSleeve Cube")
        cube.CreateSizeAttr().Set(1.0)
        UsdGeom.Xformable(cube).MakeMatrixXform().Set(Gf.Matrix4d(matrix.T.tolist()))
        stage.GetRootLayer().Save()
        stage = None
        try:
            os.link(pending, destination)
        except FileExistsError:
            pass  # An identical variant was published by another caller.
    finally:
        pending.unlink(missing_ok=True)
    return destination


def configure_scene(scene_cfg, layout, *, include_other_props=True, points=None):
    """Declare runtime bodies and static fixtures before ``BaseTask`` creation.

    Actor keys match ``layout['poses']``. The surrounding kitchen/table is
    supplied separately through ``TaskCfg.environment``. No duplicate table,
    ground, PhysicsScene, FixedJoint, or editor robot is imported.
    """
    import isaaclab.sim as sim_utils
    from isaaclab.assets import AssetBaseCfg
    from .actor.assets import usd_cfg

    paths = prepare_runtime_assets()
    if points is None:
        points = load_points(layout)
    paths["knife"] = _knife_grip_variant(paths["knife"], points)
    if points.get("banana_visual", "source") == "continuous_skin_v1":
        for i in range(8):
            name = f"banana_piece_{i}"
            paths[name] = RUNTIME / "banana_visual_seams_v1" / f"{name}.usda"
            if not paths[name].is_file():
                raise FileNotFoundError("Prepare continuous skin with scripts/prepare_banana_visual_seams.py")
    for name in ("knife", *(f"banana_piece_{i}" for i in range(8)),
                 *(("bowl", "eraser") if include_other_props else ())):
        pose = layout["poses"][name]
        setattr(scene_cfg, name, usd_cfg(name, paths[name], tuple(pose.p),
            quat=tuple(pose.q[[1, 2, 3, 0]]), collision=True))
    fixtures = [("cutting_board", "TacMindCuttingBoard"), ("knife_rack", "TacMindKnifeRack")]
    if include_other_props:
        fixtures.append(("bowl_container", "BananaBowlContainer"))
    for name, asset in fixtures:
        pose = layout["poses"][name]
        entry = "stable.usda" if name in ("knife_rack", "bowl_container") else "object.usda"
        if name == "cutting_board":
            entry = "object_cuttable_v1.usda"
        fixture_path = OBJECTS / asset / entry
        if name == "knife_rack" and points.get("knife_geometry") == "contoured_handle18":
            fixture_path = RUNTIME / "real_handle18_v2/stable_handle18.usda"
        setattr(scene_cfg, name, AssetBaseCfg(prim_path="{ENV_REGEX_NS}/" + name,
            spawn=sim_utils.UsdFileCfg(usd_path=str(fixture_path)),
            init_state=AssetBaseCfg.InitialStateCfg(pos=tuple(pose.p), rot=tuple(pose.q[[1, 2, 3, 0]]))))
    return scene_cfg


def load_points(layout, points_path=None):
    """Read local grasp/blade/cut frames, applying optional editor USD markers.

    Returns a new dictionary with three ``Pose`` values, ``cut_pose_world``,
    ``knife_grasp_world``, ``blade_pose_world``, and the validated JSON controls.
    The point convention is the gripper-center frame, not a gel or EE frame.
    """
    document = (layout.get("points_document") if points_path is None else None)
    if document is None:
        document = json.loads(Path(points_path or POINTS).read_text())
    if document.get("version") != 1 or document.get("units") != "m":
        raise ValueError("Unsupported banana point schema or units")
    if "grip_sleeve_follows_marker" in document and type(document["grip_sleeve_follows_marker"]) is not bool:
        raise ValueError("grip_sleeve_follows_marker must be boolean")
    if document.get("knife_geometry", "legacy") not in {"legacy", "source_mesh", "contoured_handle18"}:
        raise ValueError("Unknown knife_geometry")
    if document.get("banana_visual", "source") not in {"source", "continuous_skin_v1"}:
        raise ValueError("Unknown banana_visual")
    if type(document.get("enter_kerf_after_release", False)) is not bool:
        raise ValueError("enter_kerf_after_release must be boolean")
    if type(document.get("tool_feedback_refinement", False)) is not bool:
        raise ValueError("tool_feedback_refinement must be boolean")
    if type(document.get("upright_cut", False)) is not bool:
        raise ValueError("upright_cut must be boolean")
    for key in ("continuous_cut", "release_after_full_depth"):
        if type(document.get(key, False)) is not bool:
            raise ValueError(f"{key} must be boolean")
    if document.get("continuous_cut", False) and not document.get("release_after_full_depth", False):
        raise ValueError("Continuous kerf cutting requires depth-gated release")
    if document.get("release_after_full_depth", False) and not document.get("continuous_cut", False):
        raise ValueError("Depth-gated release requires continuous kerf cutting")
    for key, default, maximum in (("stroke_speed_m_s", .022, .08),
            ("transport_time_scale", .4, 1.), ("pickup_lift_speed_m_s", .015, .04)):
        value = document.get(key, default)
        if not np.isfinite(value) or not 0 < value <= maximum:
            raise ValueError(f"Invalid {key}")
    result = dict(document)
    for key in ("grasp_pose_knife", "blade_pose_knife", "cut_pose_banana"):
        raw = document[key]
        values = np.asarray(raw, dtype=float)
        if values.shape == (4, 4):
            matrix = values
        elif values.shape == (7,) and np.isfinite(values).all() and np.isclose(np.linalg.norm(values[3:]), 1):
            matrix = Pose.from_list(values).to_transformation_matrix()
        else:
            raise ValueError(f"{key} must be a rigid 4x4 matrix or xyz+wxyz pose")
        result[key] = layout["markers"].get(key, _pose(matrix))
    seam_index = document["seam_index"]
    if not isinstance(seam_index, int) or not 0 <= seam_index < 7:
        raise ValueError("Select one existing banana seam, 0 through 6")
    cuts = document.get("cut_seam_indices", [seam_index])
    if (not isinstance(cuts, list) or not cuts or len(set(cuts)) != len(cuts)
            or any(type(i) is not int or not 0 <= i < 7 for i in cuts)):
        raise ValueError("cut_seam_indices must be unique existing seam indices")
    speed = document.get("cut_speed_multiplier", 1.0)
    if not np.isfinite(speed) or not 0 < speed <= 3:
        raise ValueError("cut_speed_multiplier must be positive and at most 3")
    for key in ("approach_axis_banana", "cut_axis_banana"):
        axis = np.asarray(document[key], dtype=float)
        if axis.shape != (3,) or not np.isfinite(axis).all() or not np.isclose(np.linalg.norm(axis), 1):
            raise ValueError(f"{key} must be a unit vector")
    for key in ("pregrasp_distance_m", "knife_extract_distance_m", "knife_lift_height_m",
                "cut_approach_distance_m", "cut_end_height_banana_m"):
        if not np.isfinite(document[key]) or not 0 < document[key] <= 0.5:
            raise ValueError(f"Invalid task distance: {key}")
    if not 0 < document["gripper_close_opening_m"] < document["gripper_opening_m"] <= 0.078:
        raise ValueError("Gripper openings must be ordered and within Franka's 78 mm range")
    for name, parent, key in (("knife_grasp_world", layout["poses"]["knife"], "grasp_pose_knife"),
                              ("blade_pose_world", layout["poses"]["knife"], "blade_pose_knife"),
                              ("cut_pose_world", layout["banana_pose"], "cut_pose_banana")):
        result[name] = _pose(parent.to_transformation_matrix() @ result[key].to_transformation_matrix())
    result["seam"] = layout["seams"][seam_index]
    return result


def write_layout_snapshot(layout, points, output_path):
    """Freeze the current layout/points without referencing a mutable edit USD.

    This small layer references the frozen cuttable task_3 asset and authors all
    recorded body poses and task frames. Point controls are embedded so later
    edits to the default JSON also cannot alter the recording's replay setup.
    Existing files are never overwritten. Returns the published ``Path``.
    """
    output = Path(output_path).expanduser().resolve()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    pending = output.with_name(f".{output.stem}.{uuid4().hex}.pending.usda")
    stage = Usd.Stage.CreateNew(str(pending))
    try:
        UsdGeom.SetStageUpAxis(stage, "Z")
        UsdGeom.SetStageMetersPerUnit(stage, 1)
        world = UsdGeom.Xform.Define(stage, "/World")
        stage.SetDefaultPrim(world.GetPrim())
        props = UsdGeom.Xform.Define(stage, "/World/BananaPreparation")
        source = CUTTABLE_LAYOUT
        props.GetPrim().GetReferences().AddReference(os.path.relpath(source, output.parent), "/World")

        def set_world(path, pose):
            prim = stage.GetPrimAtPath(path)
            parent = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(prim.GetParent())).T
            local = np.linalg.inv(parent) @ pose.to_transformation_matrix()
            UsdGeom.Xformable(prim).MakeMatrixXform().Set(Gf.Matrix4d(local.T.tolist()))

        set_world(props.GetPath(), layout.get("root_pose", Pose()))
        set_world(props.GetPath().AppendChild("Banana"), layout["banana_pose"])
        for name, relative in PROP_PATHS.items():
            set_world(props.GetPath().AppendPath(relative), layout["poses"][name])
        for name in ("Ground", "Table", "PhysicsScene"):
            stage.OverridePrim(props.GetPath().AppendChild(name)).SetActive(False)
        for key, relative in (
            ("grasp_pose_knife", "Knife/body/TaskMarkers/GripFrame"),
            ("blade_pose_knife", "Knife/body/TaskMarkers/BladeFrame"),
            ("cut_pose_banana", "Banana/TaskMarkers/CutFrame"),
        ):
            marker = UsdGeom.Xform.Define(stage, props.GetPath().AppendPath(relative))
            marker.MakeMatrixXform().Set(Gf.Matrix4d(points[key].to_transformation_matrix().T.tolist()))
        document = {}
        for key, value in points.items():
            if key in ("seam", "knife_grasp_world", "blade_pose_world", "cut_pose_world"):
                continue
            if isinstance(value, Pose):
                document[key] = value.to_transformation_matrix().tolist()
            elif isinstance(value, np.ndarray):
                document[key] = value.tolist()
            else:
                document[key] = value
        props.GetPrim().CreateAttribute("newtonbench:pointsConfig", Sdf.ValueTypeNames.String).Set(json.dumps(document, sort_keys=True))
        stage.GetRootLayer().Save()
        stage = None
        # Publishing by hard link is exclusive, unlike replace(): concurrent
        # recorders cannot overwrite a snapshot created after the initial check.
        os.link(pending, output)
    finally:
        pending.unlink(missing_ok=True)

    restored_layout = load_layout(output)
    restored_points = load_points(restored_layout)
    for name, pose in layout["poses"].items():
        np.testing.assert_allclose(restored_layout["poses"][name].to_transformation_matrix(),
                                   pose.to_transformation_matrix(), atol=1e-8)
    for key in ("root_pose", "banana_pose"):
        np.testing.assert_allclose(restored_layout[key].to_transformation_matrix(),
                                   layout.get(key, Pose()).to_transformation_matrix(), atol=1e-8)
    for key in ("grasp_pose_knife", "blade_pose_knife", "cut_pose_banana"):
        np.testing.assert_allclose(restored_points[key].to_transformation_matrix(),
                                   points[key].to_transformation_matrix(), atol=1e-8)
    return output


# Clear aliases for consumers that treat the markers as a configuration file.
read_points = load_points
