"""Render PourTea and ScoopSoup recordings with the shared Kit RTX profile."""

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from envs.scene_view import (
    KITCHEN_EYE, KITCHEN_LOOK_AT, apply_collection_lighting, kit_device_args, load_render_profile,
)
from scripts.render_task import replay_selection


def pour_tea_timeline(path, recording, selected, report, device):
    import numpy as np
    from pxr import Usd, UsdGeom
    from scipy.spatial.transform import Rotation

    from skills.pour_tea.liquid_service_scene import Asset, LIQUIDS, Pose, TABLE, TABLE_POSITION
    from skills.pour_tea.robot_replay import compose, record_arm
    from skills.pour_tea.usd_replay import _make_preview, _usd_matrix, _visual_reference

    if "replay_body_q" not in recording.files:
        raise ValueError("This PourTea recording predates synchronized visual state. Collect a new episode.")
    if not np.array_equal(recording["replay_step"], recording["step"]):
        raise ValueError("PourTea visual and Xense steps do not match")
    assets = {name: Asset(ROOT / value["path"], value["position"], value["yaw_deg"])
              for name, value in report["metadata"]["replay_assets"].items()}
    labels = recording["replay_body_labels"]
    bodies = recording["replay_body_q"][selected]
    kettle_index = np.flatnonzero(labels == "kettle").item()
    props = path.with_name("pour_tea_props.usdc")
    if "replay_particles" in recording.files:
        particles = recording["replay_particles"][selected]
        frames = [(points, {"kettle": Pose(row[:3], Rotation.from_quat(row[3:]))})
                  for points, row in zip(particles, bodies[:, kettle_index], strict=True)]
        receiver_center = assets["cup"].pose().apply([-.004, -.0002, 0.])
        _make_preview(props, "pour_tea", assets, LIQUIDS["pour_tea"], frames, receiver_center=receiver_center)
    else:
        source = Usd.Stage.CreateNew(str(props))
        source.SetDefaultPrim(UsdGeom.Xform.Define(source, "/World").GetPrim())
        UsdGeom.SetStageUpAxis(source, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(source, 1.)
        source.SetTimeCodesPerSecond(float(recording["fps"]))
        source.SetFramesPerSecond(float(recording["fps"]))
        source.SetStartTimeCode(0)
        source.SetEndTimeCode(len(selected) - 1)
        for name, asset in dict(assets, table=Asset(TABLE, TABLE_POSITION)).items():
            _visual_reference(source, name, asset, props.parent).Set(_usd_matrix(asset.pose()))
        kettle = UsdGeom.Xformable(source.GetPrimAtPath("/World/kettle")).GetOrderedXformOps()[0]
        for frame, row in enumerate(bodies[:, kettle_index]):
            kettle.Set(_usd_matrix(Pose(row[:3], Rotation.from_quat(row[3:]))), frame)
        source.GetRootLayer().Save()
    stage = compose(props, path, device=device)
    record_arm(stage, labels, bodies)
    return path, np.arange(len(selected))


def portable_soup_scene(scene, scratch, expected_robot_hash):
    """Bind the recorded fluid surface and the installed, version-matched robot layer."""
    import hashlib
    from pxr import Sdf

    robot = ROOT / "assets/scenes/scoop_soup_replay/robot_scene.usda"
    if expected_robot_hash and hashlib.sha256(robot.read_bytes()).hexdigest() != expected_robot_hash:
        raise ValueError("The packaged soup robot layer differs from the recorded version")
    original = Sdf.Layer.FindOrOpen(str(scene))
    if not original:
        raise FileNotFoundError(scene)
    files = [Path(path) for path in original.subLayerPaths]
    if [p.name for p in files] != ["timeline_surfaces.usdc", "robot_scene.usda"]:
        raise ValueError("Unexpected ScoopSoup timeline composition")
    surface = scene.parent / files[0]
    if not surface.is_file():
        raise FileNotFoundError(surface)
    target = scratch / "soup_replay.usda"
    replay = Sdf.Layer.CreateNew(str(target))
    replay.TransferContent(original)
    replay.subLayerPaths = [os.path.relpath(surface, scratch), os.path.relpath(robot, scratch)]
    replay.Save()
    return target


def apply_workspace(stage, profile):
    from pxr import Gf, UsdGeom

    from envs.environment import environment_preset

    for path in ("/World/KitchenBackground", "/World/DomeLight"):
        prim = stage.GetPrimAtPath(path)
        if prim:
            prim.SetActive(False)
    environment = environment_preset(profile["environment"])
    if environment and environment.background_usd:
        background = UsdGeom.Xform.Define(stage, "/World/CollectionKitchen")
        background.GetPrim().GetReferences().AddReference(str(ROOT / environment.background_usd))
        offset = environment.background_position or (0., 0., -environment.table_height_m)
        background.AddTranslateOp().Set(Gf.Vec3d(*offset))
    if environment and environment.table_visual_usd:
        table = UsdGeom.Xform.Define(stage, "/World/CollectionTable")
        table.GetPrim().GetReferences().AddReference(str(ROOT / environment.table_visual_usd))
        table.AddTranslateOp().Set(Gf.Vec3d(.555, 0., 0.))
        table.AddScaleOp().Set(Gf.Vec3f(.75 / environment.table_size_m[0],
                                       1.5 / environment.table_size_m[1], 1.))
        original = stage.GetPrimAtPath("/World/table")
        if original and original.IsA(UsdGeom.Imageable):
            UsdGeom.Imageable(original).MakeInvisible()
    apply_collection_lighting(stage, profile["lighting"])


def render(source, output, profile, max_frames):
    from isaaclab.app import launch_simulation

    device = profile["device"]
    sys.argv.extend(["--portable-root", os.environ["NEWTONBENCH_KIT_STATE"]])
    with launch_simulation(None, {"headless": True, "enable_cameras": True, "require_kit": True,
                                  "device": device, "kit_args": kit_device_args(device)}):
        import carb.settings
        import imageio_ffmpeg
        import numpy as np
        import omni.kit.app
        import omni.replicator.core as rep
        import omni.timeline
        import omni.usd
        from PIL import Image, ImageDraw, ImageOps
        from pxr import Gf, Usd, UsdGeom

        scratch = Path(os.environ["NEWTONBENCH_RENDER_SCRATCH"])
        report = json.loads(source.with_suffix(".json").read_text())
        task = report["task"]
        with np.load(source, allow_pickle=False) as data:
            selected, fps = replay_selection(len(data["step"]), float(data["fps"]),
                                             profile["video"]["stride"], profile["video"]["speed"])
            selected = selected[:max_frames]
            steps = data["step"][selected]
            phases = data["phase"][selected]
            tactile = data["rgb"][selected]
            depth = data["depth_mm"][selected]
            dt = float(data["dt"])
            if task == "pour_tea":
                scene, timecodes = pour_tea_timeline(scratch / "pour_tea_replay.usda",
                                                      data, selected, report, device)
            else:
                scene = source.parent / report["source_scene"] if report.get("scene_path_base") == "episode" else ROOT / report["source_scene"]
                scene = portable_soup_scene(scene, scratch, report.get("scene_robot_sha256"))
                timecodes = steps

        app = omni.kit.app.get_app()
        settings = carb.settings.get_settings()
        settings.set("/app/player/playSimulations", False)
        settings.set("/app/asyncRendering", False)
        settings.set("/rtx/hydra/readTransformsFromFabricInRenderDelegate", False)
        context = omni.usd.get_context()
        if not context.open_stage(str(scene)):
            raise RuntimeError(f"Kit could not open {scene}")
        stage = context.get_stage()
        stage.SetInterpolationType(Usd.InterpolationTypeHeld)
        fps_usd = stage.GetTimeCodesPerSecond()
        if np.any(timecodes < stage.GetStartTimeCode()) or np.any(timecodes > stage.GetEndTimeCode()):
            raise ValueError("Some Xense samples are outside the USD timeline")
        if task == "scoop_soup" and not np.isclose(fps_usd * dt, 1.):
            raise ValueError("ScoopSoup USD timing differs from the Xense recording")

        camera_cfg = profile["camera"]
        width, height = camera_cfg["resolution"]
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            apply_workspace(stage, profile)
            camera = UsdGeom.Camera.Define(stage, "/World/CollectionCamera")
            eye = camera_cfg["eye"] or KITCHEN_EYE
            look_at = camera_cfg["look_at"] or KITCHEN_LOOK_AT
            camera.AddTransformOp().Set(Gf.Matrix4d(1.).SetLookAt(
                Gf.Vec3d(*eye), Gf.Vec3d(*look_at), Gf.Vec3d(0., 0., 1.)).GetInverse())
            camera.CreateHorizontalApertureAttr(20.955)
            camera.CreateVerticalApertureAttr(20.955 * height / width)
            camera.CreateFocalLengthAttr(camera_cfg["focal_length_mm"])

        clock = omni.timeline.get_timeline_interface()
        clock.set_auto_update(False)
        clock.set_end_time((stage.GetEndTimeCode() + 1) / fps_usd)
        clock.pause()
        rep.orchestrator.set_capture_on_play(False)
        product = rep.create.render_product(str(camera.GetPath()), (width, height))
        annotator = rep.AnnotatorRegistry.get_annotator("rgb")
        annotator.attach([product])
        panel_width = 240
        size = (width + panel_width, height)
        writer = imageio_ffmpeg.write_frames(str(output), size, fps=fps, codec="libx264",
                                             macro_block_size=2, output_params=["-crf", "18", "-movflags", "+faststart"])
        writer.send(None)
        try:
            for i, timecode in enumerate(timecodes):
                clock.set_current_time((float(timecode) + 1.e-4) / fps_usd)
                clock.commit()
                for _ in range(28 if i == 0 else 2):
                    app.update()
                current = clock.get_current_time() * fps_usd
                if not timecode <= current < timecode + 1:
                    raise RuntimeError(f"Kit timeline left source frame {timecode}")
                raw = annotator.get_data()
                rgb = np.asarray(raw["data"] if isinstance(raw, dict) else raw)
                if rgb.shape[:2] != (height, width) or not np.any(rgb):
                    raise RuntimeError(f"Kit returned no RGB frame for step {steps[i]}")
                canvas = Image.new("RGB", size, (18, 23, 30))
                canvas.paste(Image.fromarray(rgb[:, :, :3]))
                draw = ImageDraw.Draw(canvas)
                draw.rectangle((0, 0, width, 28), fill=(18, 23, 30))
                phase = phases[i].replace("_", " ")
                draw.text((10, 7), f"{task} | {phase} | {steps[i] * dt:.2f} s", fill="white")
                for side, label in enumerate(("Left", "Right")):
                    y = side * (height // 2)
                    draw.text((width + 12, y + 6), f"Xense {label}", fill="white")
                    inset = ImageOps.contain(Image.fromarray(tactile[i, side]),
                                             (panel_width - 20, height // 2 - 46))
                    canvas.paste(inset, (width + (panel_width - inset.width) // 2, y + 24))
                    draw.text((width + 12, y + height // 2 - 17),
                              f"Peak depth {depth[i, side].max():.3f} mm", fill="white")
                writer.send(np.asarray(canvas))
        finally:
            writer.close()
            annotator.detach([product])
            product.destroy()
        output.with_suffix(".render.json").write_text(json.dumps({
            "success": True, "renderer": "Isaac Sim Kit RTX", "device": device,
            "source": os.path.relpath(source, output.parent), "frames": len(steps), "fps": fps,
            "source_steps": steps.tolist(), "render_profile": profile, "resolution": list(size),
        }, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--render-profile-json", required=True)
    parser.add_argument("--max-frames", type=int)
    args = parser.parse_args()
    render(args.data, args.output, load_render_profile(snapshot=json.loads(args.render_profile_json)),
           args.max_frames)


if __name__ == "__main__":
    main()
