"""Motor-driven Franka sequence for grasping the kettle and metering water."""

from collections import Counter
import argparse
from dataclasses import replace
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


from .liquid_service_motion import CUP_SERVING_ML, receiver_volume, workflow
from .liquid_service_scene import LIQUIDS, Pose, ServiceFluid, scene_assets, scene_boundaries
from .environment import ARM_JOINTS, PourTeaSkillEnvironment

FPS = 30
OPENING = .074
GRASP_OPENING = .006
TCP_OFFSET = np.array([0., 0., .1128])


class HandPlanner:
    """Solve Cartesian targets against the same articulated model as the motor drives."""

    def __init__(self, env):
        self.model = env.solver.mj_model
        self.data = mujoco.MjData(self.model)
        self.slots = [int(self.model.jnt_qposadr[next(j for j in range(self.model.njnt)
                      if self.model.joint(j).name.endswith(name))]) for name in ARM_JOINTS]
        self.hand = next(b for b in range(self.model.nbody) if self.model.body(b).name.endswith("panda_hand"))
        self.bounds = env.limits[:7].T + np.array([[.002], [-.002]])

    def pose(self, q):
        self.data.qpos[self.slots] = q
        mujoco.mj_kinematics(self.model, self.data)
        rotation = Rotation.from_matrix(self.data.xmat[self.hand].reshape(3, 3))
        return Pose(self.data.xpos[self.hand] + rotation.apply(TCP_OFFSET), rotation)

    def solve(self, goal, seed):
        def residual(q):
            actual = self.pose(q)
            return np.r_[actual.position - goal.position,
                         .24 * (goal.rotation * actual.rotation.inv()).as_rotvec(), .0003 * (q - seed)]
        result = least_squares(residual, np.clip(seed, *self.bounds), bounds=self.bounds, max_nfev=65)
        error = residual(result.x)
        if np.linalg.norm(error[:3]) > .001 or np.linalg.norm(error[3:6]) > .001:
            raise RuntimeError(f"Hand waypoint is outside the continuous IK path: {goal.position.round(4)}.")
        return result.x


def interpolate(start, end, fraction):
    u = fraction**3 * (10. + fraction * (-15. + fraction * 6.))
    rotation = Rotation.from_rotvec(u * (end.rotation * start.rotation.inv()).as_rotvec())
    return Pose(start.position + u * (end.position - start.position), rotation * start.rotation)


def run(args, *, observe_sample=None, observe_replay=None, debug_artifacts=True):
    from .workspace import ASSETS, EMBODIMENT

    required = [EMBODIMENT, *(asset.path for asset in scene_assets("pour_tea").values())]
    if not args.grasp_only:
        required.extend((ASSETS / "scenes/white_stone_table/table_white_cloud.usda",
                         ASSETS / "scenes/refined_kitchen/scene.usda"))
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise SystemExit("Set NEWTONBENCH_POUR_TEA_ASSETS to the starter assets directory. Missing: "
                         + ", ".join(missing))
    assets = getattr(args, "assets", None) or scene_assets("pour_tea")
    env = PourTeaSkillEnvironment(backend="mujoco", device=args.device, assets=assets)
    planner = HandPlanner(env)
    q = env.observe()["joints_rad_or_m"][:7]
    body, phase, contacts, fluid_frames = [], [], [], []
    substeps = round(1 / (env.dt * FPS))
    liquid = LIQUIDS["pour_tea"]
    nominal_kettle = scene_assets("pour_tea")["kettle"].pose()
    initial_kettle = assets["kettle"].pose()
    local_water_center = nominal_kettle.rotation.inv().apply(liquid.center - nominal_kettle.position)
    liquid = replace(liquid, center=tuple(initial_kettle.apply(local_water_center)))
    receiver_center = assets["cup"].pose().apply([-.004, -.0002, 0.])
    fluid = None


    def take_sample(name, opening, goal=None):
        nonlocal q
        if goal is not None:
            q = planner.solve(goal, q)
        env.set_target(q, opening)
        if fluid is None:
            env.step(substeps, observe=False)
        else:
            for _ in range(substeps):
                env.step(1, observe=False)
                row = env.state.body_q.numpy()[env.kettle]
                kettle = Pose(row[:3], Rotation.from_quat(row[3:]))
                fluid.advance_to({"kettle": kettle}, 1, True)
            fluid_frames.append((fluid.q.numpy().copy(), {"kettle": kettle}))
        body.append(env.state.body_q.numpy().copy())
        phase.append(name)
        contacts.append(env.handle_contact())
        if observe_sample is not None:
            observe_sample(env, len(phase) * substeps, name, body[-1])

    def move(name, duration, opening, goal=None, stop_at_ml=None):
        start = planner.pose(q)
        count = round(duration * FPS)
        for i in range(1, count + 1):
            pose = interpolate(start, goal, i / count) if goal else None
            take_sample(name, opening, pose)
            if stop_at_ml is not None:
                current = receiver_volume("pour_tea", fluid_frames[-1][0], liquid.spacing, receiver_center)
                previous = receiver_volume("pour_tea", fluid_frames[-10][0], liquid.spacing, receiver_center)
                flow_per_second = max(0., (current - previous) * FPS / 9)
                # Account for the water already falling and the flow during the return tilt.
                if current + .34 * flow_per_second >= stop_at_ml:
                    break
        last = body[-1][env.kettle]
        print(name, round(env.time, 2), last.round(4), np.sum(contacts[-min(len(contacts), 9):], axis=0),
              f"{receiver_volume('pour_tea', fluid_frames[-1][0], liquid.spacing, receiver_center):.1f} mL" if fluid is not None else "",
              flush=True)

    def save():
        if not debug_artifacts:
            return
        args.output.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.output / "motion.npz", body_labels=env.model.body_label,
                            body_q=body, phase=phase, pad_contact=contacts, fps=FPS)

    move("settle_kettle", .30, OPENING)
    rest = body[-1][env.kettle].copy()
    approach = Rotation.from_matrix(np.array([[0., 1., 0.], [1., 0., 0.], [0., 0., -1.]]))
    if args.side:
        approach = Rotation.from_matrix(np.array([[0., 1., 0.], [0., 0., 1.], [1., 0., 0.]]))
    forward = Rotation.from_quat(rest[3:]).apply([1., 0., 0.])
    settled_heading = Rotation.from_euler("z", np.arctan2(forward[1], forward[0]))
    heading_change = settled_heading * nominal_kettle.rotation.inv()
    approach = heading_change * approach
    center = rest[:3] + heading_change.apply([0., -args.grasp_y, args.grasp_z])
    approach_axis = approach.apply([0., 0., 1.])
    move("approach_handle", 1.30, OPENING, Pose(center - .075 * approach_axis, approach))
    move("straddle_handle", .70, OPENING, Pose(center, approach))
    for opening in np.linspace(OPENING, GRASP_OPENING, 25):
        take_sample("close_gripper", opening)
    move("confirm_handle_contact", .30, GRASP_OPENING)
    if sum(all(pair) for pair in contacts[-9:]) < 5:
        save()
        raise RuntimeError("Both pads did not establish contact with the kettle handle.")
    if not args.pad_only:
        env.engage_grasp_compliance()
    move("lift_test", .70, GRASP_OPENING, Pose(center + [0., 0., .038], approach))
    move("hold_lift", .35, GRASP_OPENING)
    save()
    row = body[-1][env.kettle]
    if row[2] - rest[2] < .022 or sum(all(pair) for pair in contacts[-9:]) < 5:
        raise RuntimeError("The handle did not stay in both pads during the physical lift.")
    if args.grasp_only:
        if observe_replay is not None:
            observe_replay(env.model.body_label, body, substeps, None)
        return {"lift_height_m": float(row[2] - rest[2]),
                "bilateral_hold_samples": sum(all(pair) for pair in contacts[-9:]),
                "settled_kettle_pose_xyzw": rest.tolist(),
                "grasp_compliance": not args.pad_only}

    hand_row = body[-1][env.hand]
    hand_rotation = Rotation.from_quat(hand_row[3:])
    kettle_rotation = Rotation.from_quat(row[3:])
    hand_in_kettle = kettle_rotation.inv().apply(hand_row[:3] + hand_rotation.apply(TCP_OFFSET) - row[:3])
    rotation_in_kettle = kettle_rotation.inv() * hand_rotation

    def hand_goal(pose):
        return Pose(pose.apply(hand_in_kettle), pose.rotation * rotation_in_kettle)

    def move_kettle(name, duration, pose):
        move(name, duration, GRASP_OPENING, hand_goal(pose))
        actual = body[-1][env.kettle]
        slip = np.linalg.norm(actual[:3] - pose.position)
        orientation_error = (pose.rotation * Rotation.from_quat(actual[3:]).inv()).magnitude()
        if slip > .027 or orientation_error > .21:
            save()
            raise RuntimeError(f"Kettle moved relative to the grasp by {slip:.3f} m / {np.rad2deg(orientation_error):.1f} deg.")

    # Replay the already observed approach and lift into the liquid solver, then
    # integrate from each measured rigid substep so the cutoff uses real cup fill.
    fluid = ServiceFluid(*scene_boundaries("pour_tea", assets), liquid, dt=env.dt, device=args.device)
    for rigid in body:
        row = rigid[env.kettle]
        kettle = Pose(row[:3], Rotation.from_quat(row[3:]))
        fluid.advance_to({"kettle": kettle}, substeps, True)
        fluid_frames.append((fluid.q.numpy().copy(), {"kettle": kettle}))
    planned = assets["kettle"].pose()
    for segment in workflow("pour_tea", assets, liquid):
        if segment.name == "settle_water":
            continue
        if segment.actor:
            planned = segment.pose(planned, 1.)
            move_kettle(segment.name, segment.duration, planned)
        elif segment.name == "hold_metered_pour":
            move(segment.name, 13., GRASP_OPENING, stop_at_ml=CUP_SERVING_ML)
        else:
            move(segment.name, segment.duration, GRASP_OPENING)
    move_kettle("carry_kettle_back", 1.9, assets["kettle"].pose().translated(rest[:3] + [0., 0., .050]))
    move_kettle("set_kettle_down", .9, assets["kettle"].pose().translated(rest[:3] + [0., 0., .0015]))
    env.release_grasp_compliance()
    for opening in np.linspace(GRASP_OPENING, OPENING, 30):
        take_sample("release_handle", opening)
    hand = planner.pose(q)
    move("retreat", .8, OPENING, Pose(hand.position - .07 * approach_axis, hand.rotation))
    save()

    from .usd_replay import _make_preview, _outlet_crossings
    cup_ml = receiver_volume("pour_tea", fluid_frames[-1][0], liquid.spacing, receiver_center)
    table_ml = float((fluid_frames[-1][0][:, 2] <= liquid.spacing * .6).sum() * liquid.spacing**3 * 1e6)
    report = {"device": args.device, "solver": "Newton MuJoCo and Warp PBF",
              "settled_kettle_pose_xyzw": rest.tolist(),
              "simulated_seconds": env.time, "grasp_compliance": not args.pad_only, "serving_target_ml": CUP_SERVING_ML,
              "final_receiver_ml": cup_ml, "final_near_table_ml": table_ml,
              "particle_spacing_m": liquid.spacing, "initial_ml": len(fluid_frames[0][0]) * liquid.spacing**3 * 1e6,
              "peak_kettle_tilt_deg": max(np.rad2deg(np.arccos(np.clip(pose["kettle"].rotation.as_matrix()[2, 2], -1., 1.)))
                                           for _, pose in fluid_frames), "outlet": _outlet_crossings(fluid_frames, liquid.spacing),
              "bilateral_pad_contact_frames": dict(Counter(name for name, pair in zip(phase, contacts) if all(pair)))}
    if observe_replay is not None:
        observe_replay(env.model.body_label, body, substeps, fluid_frames)
    if not debug_artifacts:
        return report
    from .robot_replay import compose, record_arm

    np.savez_compressed(args.output / "liquid_particles.npz", particles=[positions for positions, _ in fluid_frames])
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    source = args.output / "liquid.usdc"
    _make_preview(source, "pour_tea", assets, liquid, fluid_frames)
    stage = compose(source.resolve(), (args.output / "scene.usda").resolve())
    record_arm(stage, env.model.body_label, body)
    print(json.dumps(report, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog=(
        "Set NEWTONBENCH_POUR_TEA_ASSETS to the assets directory of PourTea_Franka_Starter "
        "if the calibrated USD assets are supplied outside this checkout."
    ))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--grasp-only", action="store_true")
    parser.add_argument("--grasp-y", type=float, default=.103)
    parser.add_argument("--grasp-z", type=float, default=.117)
    parser.add_argument("--side", action="store_true")
    parser.add_argument("--pad-only", action="store_true", help="Disable the contact-gated compliant grasp model.")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
