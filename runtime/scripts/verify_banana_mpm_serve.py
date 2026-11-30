"""Independently measure Franka in-pad slip and final MPM bowl occupancy."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def inspect(archive_path):
    episode = json.loads(archive_path.with_suffix(".json").read_text())
    meta = episode["metadata"]
    with np.load(archive_path) as archive:
        if str(archive["task"]) != "banana_mpm_franka":
            raise ValueError("Expected an MPM banana archive")
        q = archive["banana_particle_q"]
        groups = archive["banana_group"]
        pads = archive["banana_gel_pose_xyzw"]
        loads = archive["banana_pad_load_n"]
        pick = archive["banana_grasp_group"]
        phase = archive["phase"]
        steps = archive["step"]
        actors = archive["actor_pose_wxyz"]
        names = archive["actor_names"].tolist()
        bowl = actors[-1, names.index("bowl")]
        bowl_rot = Rotation.from_quat(bowl[[4, 5, 6, 3]]).as_matrix()
        knife = actors[:, names.index("knife")]
        initial_grip = archive["joint_pos"][0, -2:].tolist()
        finite = all(np.isfinite(x).all() for x in (q, pads, loads, actors, archive["joint_pos"]))
        support = archive["banana_bowl_impulse_ns"] if "banana_bowl_impulse_ns" in archive else None
    cuts = meta["cuts"]
    checks = dict(
        full_recording=bool(steps[0] == 0 and steps[-1] == episode["steps"]),
        finite=bool(finite),
        collector_passed=episode["success"] is True,
        knife_lifted=bool(len(knife) and np.ptp(knife[:, 2]) > 0.08 and meta.get("pickup_success", False)),
        knife_in_rack=meta.get("knife_return_success", False),
        bowl_placed=meta.get("bowl_place_success", False),
        cuts=len(cuts) == 3 and all(c["initial_links"] == c["severed_links"] > 0 for c in cuts),
        final_support=meta.get("bowl_settle", {}).get("supported_steps") == [round(1 / episode["dt"])] * 4,
    )
    result = []
    pad_size = np.asarray(meta.get("pad_size_m", (0.0174, 0.029)))
    for group in range(4):
        held = np.flatnonzero((pick == group) & np.isin(phase, ["lift_slice", "carry_slice", "lower_slice"]))
        released = np.flatnonzero((pick == group) & (phase == "placed_settle"))
        if not len(held) or not len(released):
            checks[f"group_{group}"] = False
            continue
        mask = groups[held[0]] == group
        baseline = max(0, held[0] - 1)

        def in_pad(i):
            frame = Rotation.from_quat(pads[i, 0, 3:]).as_matrix()
            return (q[i, mask] - pads[i, :, :3].mean(0)) @ frame

        reference = in_pad(baseline)
        com = reference.mean(0)
        reference = reference - com
        slip = angle = depth = 0.0
        for i in held:
            cloud = in_pad(i)
            center = cloud.mean(0)
            slip = max(slip, float(np.linalg.norm(center - com)))
            u, _, vt = np.linalg.svd(reference.T @ (cloud - center))
            u[:, -1] *= np.linalg.det(u @ vt)
            angle = max(angle, Rotation.from_matrix(u @ vt).magnitude())
            for pad in pads[i]:
                local = (q[i, mask] - pad[:3]) @ Rotation.from_quat(pad[3:]).as_matrix()
                patch = np.all(abs(local[:, :2]) <= pad_size / 2, axis=1)
                depth = max(depth, float(local[patch, 2].max(initial=-1)) + 0.0015)
        local = (q[-1, mask] - bowl[:3]) @ bowl_rot
        rim_distance = np.linalg.norm(local - [0.0, 0.0, 0.085], axis=1)
        below_rim = local[:, 2] < 0.085
        wall_intrusion = float(np.max(rim_distance[below_rim] - 0.080, initial=0.0))
        in_bowl = bool(
            local[:, 2].min() >= 0.004
            and local[:, 2].mean() < 0.085
            and np.linalg.norm(local[:, :2], axis=1).max() < 0.086
            and wall_intrusion < 0.0015
        )
        clear = float(q[held, :, 2][:, mask].min(axis=1).max() - meta["board_bounds_m"][1][2])
        stable = steps >= steps[-1] - round(1.0 / episode["dt"])
        drift = float(np.linalg.norm(np.ptp(q[stable][:, mask].mean(axis=1), axis=0)))
        free = bool(loads[released].max() < 0.01)
        bilateral = bool(np.all(loads[held].min(axis=1) > 0.02))
        check = (
            slip <= 0.004
            and angle <= 0.15
            and depth <= 0.0025
            and clear > 0.08
            and bilateral
            and free
            and in_bowl
            and drift < 0.002
        )
        checks[f"group_{group}"] = bool(check)
        result.append(
            dict(
                group=group,
                held_frames=len(held),
                max_slip_m=slip,
                max_rotation_rad=angle,
                max_pad_indentation_m=depth,
                board_clearance_m=clear,
                bilateral=bilateral,
                released=free,
                inside=in_bowl,
                final_wall_intrusion_m=wall_intrusion,
                final_centroid_drift_m=drift,
                final_bowl_impulse_ns=None if support is None else float(support[stable, group].sum()),
            )
        )
    return dict(
        passed=all(checks.values()),
        checks=checks,
        groups=result,
        initial_finger_q_m=initial_grip,
        samples=len(steps),
        steps=int(steps[-1]),
        source=str(archive_path.resolve()),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    report = inspect(args.archive)
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["passed"] else 1)
