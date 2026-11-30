"""Replay one recorded task in RTX with synchronized bilateral tactile panels."""

import argparse
import importlib
import json
import os
from pathlib import Path
import sys
import traceback
import time
import math
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def replay_selection(frame_count, source_fps, stride=1, speed=1.0):
    """Keep state/panels at identical indices and encode the requested time scale."""
    if frame_count < 1 or stride < 1 or not math.isfinite(speed) or speed <= 0:
        raise ValueError("Need nonempty frames, positive stride and finite positive speed")
    if not math.isfinite(source_fps) or source_fps <= 0:
        raise ValueError("Source FPS must be finite and positive")
    indices = list(range(0, frame_count, stride))
    if indices[-1] != frame_count - 1:
        indices.append(frame_count - 1)
    return indices, source_fps * speed / stride


def load_replay_data(path, *, main_only=False, frame_indices=None, require_workflow=False):
    """Read only state and panels consumed by this renderer, never diagnostics.

    NPZ members are lazy: selecting keys before indexing avoids decompressing
    force fields, metrics, target labels and other recording-only arrays.
    """
    with np.load(path, allow_pickle=False) as archive:
        available = set(archive.files)
        if "task" not in available:
            raise KeyError("Replay archive is missing required field: task")
        task = archive["task"]
        name = str(task)
        # State replay, timing, ordering checks and the phase/time overlay.
        required = {
            "seed", "dt", "fps", "step", "phase", "joint_names", "joint_pos",
            "robot_root_pose_wxyz", "actor_names", "actor_pose_wxyz",
        }
        if not main_only:
            required.update(("rgb", "depth_mm"))
        if name == "banana_mpm_franka":
            required.update(("banana_particle_q", "banana_group"))
            required.update({"banana_gel_pose_xyzw", "banana_grasp_group", "banana_pad_depth_m"} & available)
        if name == "open_box":
            required.add("box_q")
        if name in ("gentle_grasp", "clean_bowl"):
            required.add("soft_node_pos_w")
        if name == "clean_bowl":
            required.add("ink_opacity")
        if require_workflow:
            required.add("workflow_stage")
        missing = required - available
        if missing:
            raise KeyError(f"Replay archive for {name!r} is missing required fields: {', '.join(sorted(missing))}")
        # Preserve the existing optional soft-node replay/error audit branch.
        selected = required
        metadata = {"seed", "dt", "fps", "joint_names", "actor_names"}
        result = {"task": task}
        for key in sorted(selected):
            value = archive[key]
            # Release each full decompressed member before reading the next.
            # This avoids retaining unrendered RGB/soft-node samples in memory.
            result[key] = value if frame_indices is None or key in metadata else value[frame_indices]
            del value
        return result


def main(argv=None):
    from isaaclab.app import add_launcher_args, launch_simulation

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--speed", type=float, default=1.0,
                        help="Playback speed; stride removes frames without changing this speed")
    parser.add_argument("--view", choices=("workspace", "scene"), default="workspace")
    parser.add_argument("--main-only", action="store_true", help="Replay state-only debug captures without tactile panels")
    parser.add_argument("--render-profile-json", help=argparse.SUPPRESS)
    add_launcher_args(parser)
    parser.set_defaults(device=None)
    args = parser.parse_args(argv)
    profile = None
    width, height = 960, 720
    if args.render_profile_json:
        from envs.scene_view import kit_device_args, load_render_profile

        profile = load_render_profile(snapshot=json.loads(args.render_profile_json))
        args.device = profile["device"]
        args.kit_args = f"{args.kit_args or ''} {kit_device_args(args.device)}".strip()
        args.stride = profile["video"]["stride"]
        args.speed = profile["video"]["speed"]
        width, height = profile["camera"]["resolution"]
    if args.stride < 1:
        parser.error("stride must be positive")
    started = time.monotonic()
    args.enable_cameras = True
    with np.load(args.data, allow_pickle=False) as archive:
        source_indices, fps = replay_selection(len(archive["step"]), float(archive["fps"]),
                                                args.stride, args.speed)
    if args.max_frames is not None:
        if args.max_frames < 1:
            parser.error("--max-frames must be positive")
        source_indices = source_indices[:args.max_frames]
    data = load_replay_data(args.data, main_only=args.main_only, frame_indices=source_indices, require_workflow=False)
    source = json.loads(args.data.with_suffix(".json").read_text())
    name = str(data["task"])
    banana = name == "banana_mpm_franka"
    if args.device is None:
        args.device = "cuda:0" if banana else "cpu"
    if banana and profile is None:
        width, height = 1920, 1080
    panel_width = 480 if banana else 320
    selected = list(range(len(source_indices)))
    report = dict(
        success=False,
        source_success=source["success"],
        task=name,
        frames=0,
        source=os.path.relpath(args.data, args.output.parent),
        layout="main" if args.main_only else "-|",
        fps=fps,
        playback_speed=args.speed,
        source_stride=args.stride,
        source_frame_indices=source_indices,
        source_steps=data["step"].tolist(),
        resolution=[width if args.main_only else width + panel_width, height],
        full_episode=source.get("full_episode", True),
        execution_scope=source.get("execution_scope", "full_task"),
        synchronization="one recorded state index for all views",
        error=None,
        max_joint_error=0.0,
        max_actor_error=0.0,
        max_node_error=0.0,
        partial=bool(args.max_frames),
        view=args.view,
        environment=source.get("environment"),
    )
    if profile is not None:
        report.update(renderer="Isaac Sim Kit RTX", device=args.device, render_profile=profile)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def flush():
        report["elapsed_wall_seconds"] = round(time.monotonic() - started, 3)
        args.output.with_suffix(".render.json").write_text(
            json.dumps(report, indent=2) + "\n"
        )

    flush()
    writer = task = None
    try:
        from isaaclab.sim import SimulationCfg, SimulationContext
        from isaaclab_newton.physics import NewtonCfg, MJWarpSolverCfg
        from isaaclab_visualizers.kit import KitVisualizerCfg
        import torch
        import imageio_ffmpeg
        from PIL import Image, ImageDraw, ImageOps

        eye = (0.85, -0.65, 0.50)
        look = (0.4, 0, 0.14)
        if banana:
            eye, look = ((.15, -1.24, .88), (.54, -.05, .105)) if "workflow_completed" in source["metadata"] else ((.77, -.64, .39), (.43, -.337, .061))
        if name == "gentle_grasp":
            eye = (0.7, -0.45, 0.35)
        if name == "clean_bowl":
            eye = (0.85, -0.6, 0.55)
            look = (0.43, 0.07, 0.11)
        if args.view == "scene":
            from envs.scene_view import KITCHEN_EYE, KITCHEN_LOOK_AT
            eye, look = ((1.32, .35, .83), (.20, -.23, .24)) if banana else (KITCHEN_EYE, KITCHEN_LOOK_AT)
        if profile is not None and profile["camera"]["eye"] is not None:
            eye, look = profile["camera"]["eye"], profile["camera"]["look_at"]
        report.update(camera_eye=list(eye),camera_lookat=list(look))
        solver_cfg = MJWarpSolverCfg()
        if name == "gentle_grasp":
            from envs.actor.physics import CoupledSoftBodyCfg

            solver_cfg = CoupledSoftBodyCfg()
        cfg = SimulationCfg(
            dt=float(data["dt"]),
            device=args.device,
            physics=NewtonCfg(solver_cfg=solver_cfg),
            visualizer_cfgs=[
                KitVisualizerCfg(
                    headless=True,
                    window_width=width,
                    window_height=height,
                    eye=eye,
                    lookat=look,
                )
            ],
        )
        sys.argv.extend(["--portable-root", os.environ["NEWTONBENCH_KIT_STATE"]])
        with launch_simulation(cfg, args):
            module_name = name
            from envs import task_module
            module_path = task_module(module_name)
            module = importlib.import_module(module_path)
            kw = dict(sim=cfg, seed=int(data["seed"]))

            if name == "gentle_grasp":
                kw.update(split="validation", object_asset=source["object_asset"])
            if name == "open_box":
                kw["initial_open_deg"] = source.get("metadata", {}).get("initial_open_deg", 3.)
            if name == "clean_bowl":
                kw.update(
                    stain_region=source["stain_region"],
                    stain_count=source.get("stain_count"),
                )
            if banana:
                kw["legacy_surface"] = source["metadata"].get("surface_source") != "TacMindCutting/banana"
            tc = module.TaskCfg(**kw)
            if banana and "workflow_completed" not in source["metadata"]:
                from envs.banana_preparation import TaskCfg as PreparationCfg
                tc.scene.bowl = PreparationCfg().scene.bowl
            from envs.environment import TabletopCfg

            if banana and profile is not None:
                from envs.environment import environment_preset
                tc.environment = environment_preset(profile["environment"])
                report["environment"] = tc.environment.to_dict() if tc.environment else None
            elif "environment" in source:
                environment = source["environment"]
                tc.environment = TabletopCfg.from_dict(environment) if environment is not None else None
            # Replay the embodiment used by the recording, including old runs.
            if source.get("embodiment"):
                tc.robot.robot.spawn.usd_path = str(ROOT / source["embodiment"])
            if name == "open_box":
                pose = source.get("metadata", {}).get("box_reset_pose_xyzw")
                if pose is None:
                    base_index = data["actor_names"].tolist().index("box_base")
                    base = data["actor_pose_wxyz"][0, base_index]
                    pose = base[[0, 1, 2, 4, 5, 6, 3]]
                tc.scene.box.init_state.pos = tuple(pose[:3])
                tc.scene.box.init_state.rot = tuple(pose[3:])
            if name == "gentle_grasp" and tc.scene.left_support is not None:
                actor_names = data["actor_names"].tolist()
                if "left_support" in actor_names:
                    pose = data["actor_pose_wxyz"][0, actor_names.index("left_support")]
                    tc.scene.left_support.init_state.pos = tuple(pose[:3])
                    tc.scene.left_support.init_state.rot = tuple(pose[[4, 5, 6, 3]])
            tc.robot.curobo_enabled = False
            task = module.Task(tc, sim=SimulationContext(tc.sim))
            task.reset(replay=True)
            if banana:
                from envs.banana_replay import replay_fruit
                task.cut_planes = source["metadata"].get("cut_planes", [])
                task.cut_fronts = source["metadata"].get("cut_fronts", [])
            finger_hulls = None

            robot = task._robot_manager.robot
            if list(robot.joint_names) != data["joint_names"].tolist():
                raise RuntimeError("Joint ordering mismatch")
            from envs.utils import Pose

            visualizer = next(
                v for v in task.sim.visualizers if v.cfg.visualizer_type == "kit"
            )
            if profile is not None:
                import omni.usd
                from pxr import UsdGeom
                from envs.scene_view import apply_collection_lighting

                stage = omni.usd.get_context().get_stage()
                apply_collection_lighting(stage, profile["lighting"])
                camera = UsdGeom.Camera(stage.GetPrimAtPath(
                    visualizer._controlled_camera_path or "/OmniverseKit_Persp"))
                if camera:
                    camera.CreateFocalLengthAttr(profile["camera"]["focal_length_mm"])
            def video_writer(path):
                return imageio_ffmpeg.write_frames(
                    str(path), tuple(report["resolution"]), fps=fps, codec="libx264",
                    macro_block_size=2, output_params=["-crf", "19", "-movflags", "+faststart"])

            writer = video_writer(args.output)
            writer.send(None)
            for frame, index in enumerate(selected):
                q = torch.tensor(data["joint_pos"][index : index + 1], device=args.device)
                robot.write_joint_position_to_sim_index(position=q)
                robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(q))
                root = data["robot_root_pose_wxyz"][index]
                robot.write_root_pose_to_sim_index(
                    root_pose=torch.tensor(
                        np.r_[root[:3], root[4:], root[3]][None],
                        device=args.device,
                        dtype=torch.float32,
                    )
                )
                if name == "open_box":
                    boxq = torch.tensor(data["box_q"][index : index + 1], device=args.device)
                    task.box.write_joint_position_to_sim_index(position=boxq)
                    task.box.write_joint_velocity_to_sim_index(
                        velocity=torch.zeros_like(boxq)
                    )
                for actor_name, pose in zip(
                    data["actor_names"].tolist(), data["actor_pose_wxyz"][index]
                ):
                    actor = task._actor_manager.actors[actor_name]
                    if getattr(actor, "deformable", False):
                        actor.write_nodes(data["soft_node_pos_w"][index])
                    elif name != "open_box":
                        actor.set_pose(Pose.from_list(pose))
                task.sim.forward()
                task.scene.update(float(data["dt"]))
                task._actor_manager.update_visuals()
                if name == "clean_bowl":
                    from envs.utils.stains import update_stain

                    update_stain(task.stain_attrs, data["ink_opacity"][index])
                report["max_joint_error"] = max(
                    report["max_joint_error"],
                    float((robot.data.joint_pos.torch - q).abs().max()),
                )
                actual = np.asarray(
                    [
                        task._actor_manager.actors[n].get_pose().tolist()
                        for n in data["actor_names"]
                    ]
                )
                report["max_actor_error"] = max(
                    report["max_actor_error"],
                    float(np.max(np.abs(actual - data["actor_pose_wxyz"][index]))),
                )
                if "soft_node_pos_w" in data:
                    soft = task.sponge if name == "clean_bowl" else task.prism
                    report["max_node_error"] = max(
                        report["max_node_error"],
                        float(
                            np.max(
                                np.abs(soft.nodes() - data["soft_node_pos_w"][index])
                            )
                        ),
                    )
                if banana:
                    finger_hulls = replay_fruit(task, data, index, source["metadata"], report, finger_hulls)
                    task.sim.render()
                for _ in range(12 if frame == 0 else 2):
                    rgb = visualizer.render_rgb_array()
                if not np.isfinite(rgb).all() or not np.any(rgb):
                    raise RuntimeError("Invalid/black RTX frame")
                canvas = Image.new("RGB", tuple(report["resolution"]), (18, 23, 30))
                canvas.paste(Image.fromarray(rgb), (0, 0))
                draw = ImageDraw.Draw(canvas)
                if not banana:
                    draw.rectangle((0, 0, width, 25), fill=(18, 23, 30))
                    title = f'{"DEBUG | " if not report["full_episode"] else ""}{name}'
                    draw.text(
                        (10, 7),
                        f'{title} | {data["phase"][index]} | t={int(data["step"][index])*float(data["dt"]):.2f}s',
                        fill="white",
                    )
                for side, label in enumerate(() if args.main_only else ("Xense LEFT", "Xense RIGHT")):
                    rgb_width = panel_width
                    y = side * (height // 2)
                    image = ImageOps.contain(
                        Image.fromarray(data["rgb"][index, side]), (rgb_width - 20, height // 2 - 45)
                    )
                    canvas.paste(
                        image, (width + (rgb_width - image.width) // 2, y + 25)
                    )
                    draw.text((width + 13, y + 5), label, fill="white")
                    draw.text(
                        (width + 13, y + height // 2 - 18),
                        f'depth={data["depth_mm"][index,side].max():.3f} mm',
                        fill="white",
                    )
                writer.send(np.asarray(canvas))
                report["frames"] += 1
                if frame % 50 == 0:
                    flush()
                    print("RENDER_FRAME", name, frame, len(selected), flush=True)
            if writer is not None:
                writer.close()
                writer = None
            report["success"] = bool(
                source["success"]
                and not args.max_frames
                and max(
                    report["max_joint_error"],
                    report["max_actor_error"],
                    report["max_node_error"],
                    report.get("max_particle_error_m", 0.0),
                )
                < 1e-5
            )
            report["duration_s"] = report["frames"] / fps
            flush()
            task.close()
            task = None
    except Exception as exc:
        report.update(success=False, error=f"{type(exc).__name__}: {exc}")
        traceback.print_exc()
    finally:
        if writer is not None:
            writer.close()
        flush()
        print(
            "RENDER_PASS" if report["success"] else "RENDER_FAIL",
            json.dumps(report),
            flush=True,
        )
    if profile is not None:
        return 0 if (not report["error"] and report["frames"] and
                     max(report["max_joint_error"], report["max_actor_error"], report["max_node_error"]) < 1e-5) else 1
    return 0 if report["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
