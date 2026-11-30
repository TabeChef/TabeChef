"""Collect the existing contact-driven PourTea expert with Xense."""

from types import SimpleNamespace
from dataclasses import asdict, replace

import numpy as np
import trimesh

from envs.native_collection import NativeEpisode, gel_poses
from envs.sensors.pose_capture import ReplayTarget
from skills.pour_tea.__main__ import FPS, run
from skills.pour_tea.environment import _kettle_hulls
from skills.pour_tea.liquid_service_scene import cup_shell, scene_assets
from skills.pour_tea.workspace import ROOT, WORKSPACE


def sample_reset(seed, *, grasp_only=False, xy_jitter_mm=0., cup_xy_jitter_mm=None,
                 kettle_xy_jitter_mm=0., kettle_yaw_jitter_deg=0.):
    assets = scene_assets("pour_tea")
    actor = "kettle" if grasp_only else "cup"
    cup_range = 0. if cup_xy_jitter_mm is None else cup_xy_jitter_mm
    ranges = (xy_jitter_mm, cup_range, kettle_xy_jitter_mm, kettle_yaw_jitter_deg)
    if not np.isfinite(ranges).all() or min(ranges) < 0:
        raise ValueError("PourTea jitter ranges must be finite and nonnegative")
    if xy_jitter_mm and (cup_xy_jitter_mm is not None or kettle_xy_jitter_mm):
        raise ValueError("Use either the legacy XY jitter or the explicit cup and kettle XY ranges")
    cup_rng, kettle_rng, yaw_rng = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3)]
    offsets = {
        "cup": cup_rng.uniform(-cup_range, cup_range, 2),
        "kettle": kettle_rng.uniform(-kettle_xy_jitter_mm, kettle_xy_jitter_mm, 2),
    }
    if xy_jitter_mm:
        offsets[actor] = np.random.default_rng(seed).uniform(-xy_jitter_mm, xy_jitter_mm, 2)
    yaw_delta = float(yaw_rng.uniform(-kettle_yaw_jitter_deg, kettle_yaw_jitter_deg))
    reset = {}
    for name, asset in assets.items():
        offset = np.r_[offsets[name] / 1000., 0.]
        yaw_offset = yaw_delta if name == "kettle" else 0.
        position = tuple(np.asarray(asset.position) + offset)
        assets[name] = replace(asset, position=position, yaw_deg=asset.yaw_deg + yaw_offset)
        reset[name] = dict(nominal_m=list(asset.position), offset_m=offset.tolist(),
                           actual_reset_m=list(position), nominal_yaw_deg=asset.yaw_deg,
                           yaw_offset_deg=yaw_offset, actual_reset_yaw_deg=assets[name].yaw_deg)
    return assets, reset


def _check_reset_footprints(assets, kettle_parts):
    table_center = np.asarray(WORKSPACE.table_center_xy)
    half_size = np.asarray(WORKSPACE.table_size_m[:2]) / 2
    footprints = (
        ("kettle", np.concatenate([mesh.vertices for _, mesh in kettle_parts])),
        ("cup", cup_shell().vertices),
    )
    bounds = {}
    for name, vertices in footprints:
        xy = assets[name].pose().apply(vertices)[:, :2]
        lower, upper = xy.min(axis=0), xy.max(axis=0)
        if np.any(lower < table_center - half_size) or np.any(upper > table_center + half_size):
            raise ValueError(f"PourTea {name} reset extends past the table edge")
        bounds[name] = (lower, upper)
    kettle_min, kettle_max = bounds["kettle"]
    cup_min, cup_max = bounds["cup"]
    if np.all(kettle_min < cup_max) and np.all(cup_min < kettle_max):
        raise ValueError("PourTea kettle and cup reset footprints overlap")


def collect_pour_tea(output, seed, device, *, grasp_only=False, xy_jitter_mm=0.,
                     cup_xy_jitter_mm=None, kettle_xy_jitter_mm=0., kettle_yaw_jitter_deg=0.,
                     render_profile=None):
    assets, reset = sample_reset(
        seed, grasp_only=grasp_only, xy_jitter_mm=xy_jitter_mm, cup_xy_jitter_mm=cup_xy_jitter_mm,
        kettle_xy_jitter_mm=kettle_xy_jitter_mm, kettle_yaw_jitter_deg=kettle_yaw_jitter_deg,
    )
    actor = "kettle" if grasp_only else "cup"
    position = dict(actor=actor, seed=seed, **{key: reset[actor][key] for key in (
        "nominal_m", "offset_m", "actual_reset_m")})
    reset_metadata = dict(
        position_randomization=position,
        pose_randomization=dict(seed=seed, **reset),
        environment=asdict(WORKSPACE),
        replay_assets={
            name: dict(path=str(asset.path.relative_to(ROOT)), position=list(asset.position), yaw_deg=asset.yaw_deg)
            for name, asset in assets.items()
        },
    )
    cup = assets["cup"].pose()
    cup_pose = np.r_[cup.position, cup.rotation.as_quat()]
    # Match the compound handle used by Newton's actual pad contacts.
    kettle_parts = list(_kettle_hulls(assets["kettle"]))
    _check_reset_footprints(assets, kettle_parts)
    handle = trimesh.util.concatenate([mesh for name, mesh in kettle_parts
                                      if name.startswith("handle_")])
    target = ReplayTarget(handle.vertices, handle.faces)
    skill_id = "grasp_kettle" if grasp_only else "pour_tea"
    capture = NativeEpisode("pour_tea", {"kettle_handle": target}, "kettle_handle",
                            1 / 600, FPS / 3, kind="skill", skill_id=skill_id, render_profile=render_profile)

    replay = {}
    replay_steps = []

    def sample(env, step, phase, body):
        if step % (3 * round(1 / (env.dt * FPS))):
            return
        kettle = body[env.kettle]
        capture.capture(step, phase, skill_id, env.state.joint_q.numpy()[env.q_slots],
                        env.control.joint_target_q.numpy()[env.target_slots], body[env.hand],
                        gel_poses(body[env.fingers], np.asarray(env.gel_local)),
                        "kettle_handle", kettle, (kettle, cup_pose))
        replay_steps.append(step)

    def save_replay(labels, body, substeps, fluid_frames):
        steps = np.asarray(replay_steps, dtype=np.int64)
        indices = steps // substeps - 1
        if np.any(steps % substeps) or np.any(indices < 0) or np.any(indices >= len(body)):
            raise ValueError("PourTea tactile steps do not match the recorded physics")
        replay.update(replay_body_labels=np.asarray(labels), replay_step=steps,
                      replay_body_q=np.stack([body[index] for index in indices]))
        if fluid_frames is not None:
            if len(fluid_frames) != len(body):
                raise ValueError("PourTea liquid and rigid states do not share a timeline")
            replay["replay_particles"] = np.stack([fluid_frames[index][0] for index in indices])

    args = SimpleNamespace(device=device, grasp_only=grasp_only,
                           grasp_y=.103, grasp_z=.117, side=False, pad_only=False, output=output, assets=assets)
    try:
        metrics = run(args, observe_sample=sample, observe_replay=save_replay, debug_artifacts=False)
        metrics.update(reset_metadata)
        if grasp_only:
            success = True  # The expert checked lift and bilateral support before returning.
        else:
            success = (abs(metrics["final_receiver_ml"] - metrics["serving_target_ml"]) <= 10
                       and metrics["final_near_table_ml"] <= 5)
            metrics.update(accepted_volume_error_ml=10, accepted_near_table_ml=5)
        return capture.save(output, seed, ("kettle", "cup"), success, metrics,
                            completed=(skill_id,) if success else (), replay_arrays=replay)
    except Exception as exc:
        if not output.exists() and not output.with_suffix(".json").exists():
            capture.save(output, seed, ("kettle", "cup"), False, reset_metadata,
                         error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        capture.close()
