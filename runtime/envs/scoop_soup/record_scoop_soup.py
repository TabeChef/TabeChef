"""Align the ScoopSoup USD timeline and Xense sidecar into a workflow recording."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace

import newton
import numpy as np
from pxr import Usd, UsdGeom
from scipy.spatial.transform import Rotation

from envs.collection_io import write_archive
from envs.skill_task.pour_tea_skill import ARM_JOINTS, FINGER_JOINTS
from envs.scoop_soup.full_demo import LADLE, LID, PHASES, joint_pose, sampled_bodies
from skills.scoop_soup.stir import StirWorkspace
from envs.scoop_soup.xense import LID_PHASES, TARGETS, capture, xyzw


ACTORS = {"cooker": "/World/cooker", "lid": LID, "ladle": LADLE, "bowl": "/World/bowl"}


def _aligned_sections(timeline, frames, stride):
    ordered = tuple(section["phase"] for section in timeline["sections"])
    legacy = tuple(phase for phase in PHASES if phase != "reset")
    if ordered not in (tuple(PHASES), legacy):
        raise ValueError("ScoopSoup workflow sections are missing or out of order")
    start = 0
    windows, labels = [], []
    for section in timeline["sections"]:
        end = section["end_frame"]
        if section["start_frame"] != start or end < start:
            raise ValueError("ScoopSoup sections must cover contiguous source frames")
        window = np.arange(start, end + 1, stride)
        if len(window) < 2:
            raise ValueError(f"Missing training samples for {section['phase']}")
        windows.append(window)
        labels.extend([section["phase"]] * len(window))
        start = end + 1
    if start != timeline["frame_count"] or not np.array_equal(frames, np.concatenate(windows)):
        raise ValueError("Xense frames do not cover the complete ScoopSoup timeline at the recorded stride")
    return np.array(labels)


def _wxyz(poses):
    return np.asarray(poses)[..., [0, 1, 2, 6, 3, 4, 5]]


def _same_pose(recorded, replayed):
    return (np.allclose(recorded[..., :3], replayed[..., :3], atol=1.e-5, rtol=0)
            and np.allclose(np.abs(np.sum(recorded[..., 3:] * replayed[..., 3:], axis=-1)),
                            1., atol=1.e-5, rtol=0))


def _motion(stage, frames, actors, targets, tactile):
    env = StirWorkspace()
    planner = SimpleNamespace(env=env, lower=env.limits[:7, 0])
    q = env.model.joint_q.numpy().copy()
    fk_state = env.model.state()
    gels = {p.GetParent().GetName(): p for p in stage.Traverse() if p.GetName() == "GelSurface"
            and p.GetPath().HasPrefix("/World/Franka")}
    pads = [gels[name] for name in ("panda_leftfinger", "panda_rightfinger")]
    robot_links = [i for i, label in enumerate(env.model.body_label) if label.startswith("/panda/")]
    positions, ee, actor_poses = [], [], []
    max_position_error, max_angle_error = 0., 0.
    for step, actor, gel_pose, target_pose in zip(frames, tactile["target_actor"],
                                                  tactile["gel_pose_xyzw"], tactile["target_pose_xyzw"]):
        cache = UsdGeom.XformCache(Usd.TimeCode(float(step)))
        if not (_same_pose(gel_pose, np.array([xyzw(cache, p) for p in pads]))
                and _same_pose(target_pose, xyzw(cache, targets[actor]))):
            raise ValueError(f"Xense poses disagree with the ScoopSoup USD at frame {step}")
        bodies = sampled_bodies(env, stage, float(step))
        joints = joint_pose(planner, bodies)
        q[env.q_slots] = joints
        env.state.joint_q.assign(q)
        newton.eval_fk(env.model, env.state.joint_q, env.model.joint_qd, fk_state)
        reconstructed = fk_state.body_q.numpy()[robot_links]
        expected = bodies[robot_links]
        pos_error = np.linalg.norm(reconstructed[:, :3] - expected[:, :3], axis=1).max()
        angle_error = (Rotation.from_quat(reconstructed[:, 3:]).inv()
                       * Rotation.from_quat(expected[:, 3:])).magnitude().max()
        max_position_error = max(max_position_error, float(pos_error))
        max_angle_error = max(max_angle_error, float(angle_error))
        positions.append(joints)
        ee.append(_wxyz(bodies[env.hand]))
        actor_poses.append(_wxyz([xyzw(cache, prim) for prim in actors.values()]))
    if max_position_error > .002 or max_angle_error > .02:
        raise ValueError(f"Replay joint reconstruction missed the recorded robot poses "
                         f"({max_position_error:.4g} m, {max_angle_error:.4g} rad)")
    return dict(joint_pos=np.asarray(positions), ee_pose_wxyz=np.asarray(ee),
                actor_pose_wxyz=np.asarray(actor_poses), actor_names=np.array(tuple(actors)),
                joint_names=np.array((*ARM_JOINTS, *FINGER_JOINTS))), {
                    "max_robot_link_position_error_m": max_position_error,
                    "max_robot_link_rotation_error_rad": max_angle_error,
                }


def _read_tactile(path):
    info = json.loads(path.with_suffix(".json").read_text())
    fields = ("rgb", "depth_mm", "flow_mm", "force", "resultant_force_local_n",
              "gel_pose_xyzw", "target_pose_xyzw", "target_actor")
    with np.load(path, allow_pickle=False) as archive:
        return info, archive["source_frame"], {name: archive[name] for name in fields}


def _collection_tactile(folder, device, *, configured):
    # Compute a fresh sensor sidecar from the selected source trajectory.
    with tempfile.TemporaryDirectory() as scratch:
        fresh = Path(scratch) / "xense_tactile.npz"
        capture(folder, fresh, device, stride=3)
        return _read_tactile(fresh)


def record_scoop_soup(folder, output, *, device="cpu", render_profile=None):
    folder, output = Path(folder).resolve(), Path(output).resolve()
    report_path = output.with_suffix(".json")
    if output.exists() or report_path.exists():
        raise FileExistsError(f"Recording or report already exists: {output}")
    scene = folder / "scene.usda"
    timeline = json.loads((folder / "timeline.json").read_text())
    stage = Usd.Stage.Open(str(scene))
    if not stage or stage.GetCompositionErrors() or stage.GetStartTimeCode() != 0:
        raise ValueError("ScoopSoup requires a complete zero-based USD replay")
    if (stage.GetEndTimeCode() != timeline["frame_count"] - 1
            or stage.GetTimeCodesPerSecond() != timeline["fps"]):
        raise ValueError("ScoopSoup timeline does not match the USD time range")
    tactile_info, steps, tactile = _collection_tactile(folder, device, configured=render_profile is not None)
    stride = tactile_info["stride"]
    if not isinstance(stride, int) or stride < 1 or tactile_info["source_fps"] != timeline["fps"]:
        raise ValueError("ScoopSoup tactile sample timing is invalid")
    actors = {name: stage.GetPrimAtPath(path) for name, path in ACTORS.items()}
    targets = {name: stage.GetPrimAtPath(path) for name, path in TARGETS.items()}
    if not all((*actors.values(), *targets.values())):
        raise ValueError("ScoopSoup replay is missing one or more tracked actors")
    if steps.ndim != 1 or steps.dtype.kind not in "iu" or tactile_info["samples"] != len(steps):
        raise ValueError("ScoopSoup tactile sidecar must identify one frame per sample")
    phases = _aligned_sections(timeline, steps, stride)
    expected_targets = np.where(np.isin(phases, LID_PHASES), "lid_handle", "ladle")
    if not np.array_equal(tactile["target_actor"], expected_targets):
        raise ValueError("ScoopSoup tactile target labels do not match the workflow")
    if (any(len(value) != len(steps) for value in tactile.values())
            or any(not np.isfinite(tactile[name]).all() for name in tactile if name != "target_actor")):
        raise ValueError("ScoopSoup tactile samples must be finite and aligned")
    motion, validation = _motion(stage, steps, actors, targets, tactile)
    valid = not any(timeline["collision_candidate_frames"].values())
    with scene.open("rb") as handle:
        source_id = "scoop_soup:" + hashlib.file_digest(handle, "sha256").hexdigest()
    bundled = Path(__file__).resolve().parents[2] / "assets/scenes/scoop_soup_replay"
    base = "project" if folder == bundled else "episode"
    scene_ref = os.path.relpath(scene, bundled.parents[2] if base == "project" else output.parent)
    tactile_info["input_scene"] = scene_ref
    report = dict(task="scoop_soup", success=valid, full_episode=True, collection_kind="long_horizon",
        execution_scope="assembled_replay", joint_state_source="usd_replay_kinematics",
        success_definition="complete aligned replay with no reported assembly collision candidates",
        split_group=source_id, framecount=len(steps), source_scene=scene_ref, scene_path_base=base,
        scene_robot_sha256=hashlib.sha256((bundled / "robot_scene.usda").read_bytes()).hexdigest(),
        metadata=dict(workflow_completed=[section["phase"] for section in timeline["sections"]] if valid else [],
                      timeline=timeline,
                      pose_reconstruction=validation, tactile=tactile_info))
    if render_profile is not None:
        report["render_profile"] = render_profile
    arrays = dict(motion, step=steps, phase=phases, workflow_stage=phases,
                  task="scoop_soup", dt=1 / timeline["fps"], fps=timeline["fps"] / stride,
                  tactile_target_actor=tactile["target_actor"], gel_poses_xyzw=tactile["gel_pose_xyzw"],
                  **{name: tactile[name] for name in ("rgb", "depth_mm", "flow_mm", "force", "resultant_force_local_n")})
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as directory:
        pending = Path(directory) / "episode.npz"
        pending_report = pending.with_suffix(".json")
        write_archive(pending, arrays)
        pending_report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        os.link(pending, output)
        try:
            os.link(pending_report, report_path)
        except OSError:
            output.unlink()
            raise
    return report
