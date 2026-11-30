"""Try opening the ScoopSoup cooker with a passive Newton hinge."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from pxr import UsdGeom
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation
import warp as wp

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from envs.liquid_service_scene import Pose, cooker_hinge, source_mesh
from envs.skill_task.pour_tea_skill import PourTeaSkillEnvironment, _newton_mesh, _transform
from skills.scoop_soup.pickup import SCENE, hand_drift, plan_joint_targets, write_replay

ARM_DAMPING_SCALE = 1.25


class CookerOpening(PourTeaSkillEnvironment):
    scene_name = "scoop_soup"
    object_name = "lid"

    def __init__(self, *, arm_damping_scale=ARM_DAMPING_SCALE, ladle_rest=None, bowl_offset_xy=(0., 0.)):
        self.ladle_rest = ladle_rest
        self.bowl_offset_xy = bowl_offset_xy
        super().__init__(arm_damping_scale=arm_damping_scale)
        self.dt = 1 / 3600

    def _add_objects(self, builder, assets, contact):
        cooker = assets["cooker"].pose()
        stage = assets["cooker"].open()
        pivot, axis, stop = cooker_hinge(stage)
        self.cooker = cooker
        self.pivot, self.axis, self.stop = cooker.apply(pivot), cooker.rotation.apply(axis), stop
        lid_mesh = source_mesh(stage, "part_04/mesh_cooker_lid")
        handle = source_mesh(stage, "part_04/mesh_lid_handle")
        # Keep the underside of the handle open. A single hull across the
        # whole arch fills the space between the crossbar and the lid.
        left = handle.slice_plane([-.028, 0., 0.], [-1., 0., 0.])
        right = handle.slice_plane([.028, 0., 0.], [1., 0., 0.])
        bar = handle.slice_plane([-.028, 0., 0.], [1., 0., 0.])
        bar = bar.slice_plane([.028, 0., 0.], [-1., 0., 0.])
        self.handle = bar.bounds.mean(0)
        lid_prim = stage.GetPrimAtPath("/World/part_04")
        self.lid_local = UsdGeom.XformCache().GetLocalToWorldTransform(lid_prim)
        self.lid = builder.add_link(
            xform=_transform(cooker), mass=.24, com=wp.vec3(*lid_mesh.bounds.mean(0)),
            inertia=wp.diag(wp.vec3(.0011, .0012, .002)), lock_inertia=True, label="lid",
        )
        joint = builder.add_joint_revolute(
            -1, self.lid, parent_xform=_transform(Pose(self.pivot, cooker.rotation)),
            child_xform=_transform(Pose.at(pivot)), axis=wp.vec3(*axis),
            limit_lower=np.deg2rad(stop), limit_upper=0., limit_ke=900., limit_kd=8.,
            target_ke=0., target_kd=0., damping=.035, label="cooker/lid_hinge",
        )
        self.lid_slot = builder.joint_q_start[joint]
        builder.add_articulation([joint], label="cooker")

        cooker_body = builder.add_shape_convex_hull(
            -1, xform=_transform(cooker), label="cooker/body", cfg=contact,
            mesh=_newton_mesh(source_mesh(stage, "part_00/mesh_cooker_body_shell").convex_hull),
        )
        self.lid_handle_shapes = []
        self.lid_shapes = []
        self.tableware_shapes = []
        for name, mesh in (("lid", lid_mesh), ("crossbar", bar), ("handle_left", left), ("handle_right", right)):
            shape = builder.add_shape_convex_hull(self.lid, mesh=_newton_mesh(mesh.convex_hull),
                                                 label=f"cooker/{name}", cfg=contact)
            if name != "lid":
                self.lid_handle_shapes.append(shape)
            self.lid_shapes.append(shape)
            builder.add_shape_collision_filter_pair(cooker_body, shape)
        for name, path in (("bowl", "part_00/mesh_node"), ("ladle", "part_00/model")):
            asset = assets[name]
            pose = asset.pose()
            if name == "bowl":
                self.bowl_position = pose.position + np.r_[self.bowl_offset_xy, 0.]
                pose = pose.translated(self.bowl_position)
            elif self.ladle_rest is not None:
                pose = Pose.at((*self.ladle_rest[:2], pose.position[2]), self.ladle_rest[2])
                self.ladle_rest = pose
            mesh = source_mesh(asset.open(), path).convex_hull
            mesh.apply_scale(asset.scale)
            shape = builder.add_shape_convex_hull(-1, xform=_transform(pose),
                                                 mesh=_newton_mesh(mesh), label=name, cfg=contact)
            self.tableware_shapes.append(shape)

        for dof in self.target_slots:
            builder.joint_limit_ke[dof] = 600.
            builder.joint_limit_kd[dof] = 4.
        for dof in self.target_slots[-2:]:
            builder.joint_target_ke[dof] = 2600.
            builder.joint_target_kd[dof] = 8.
        for i, body in enumerate(builder.shape_body):
            builder.shape_material_ke[i] = 5500.
            builder.shape_material_kd[i] = 5.
            builder.shape_material_kf[i] = 12.
            if body in self.fingers:
                builder.shape_material_kf[i] = 250.
                builder.shape_material_mu[i] = 1.15


def attempt(env, target_angle, height, opening, roll, tactile=None, *, approach_offset_xy=(0., 0.), grip_yaw=0.,
            continuous_pull=False):
    def grip(angle, clearance=0., offset_xy=(0., 0.)):
        lid = env.cooker.turned(env.pivot, env.axis, np.deg2rad(-angle))
        local = env.handle + [*offset_xy, height + clearance]
        rotation = Rotation.from_euler("ZX", [grip_yaw, 180. + roll], degrees=True)
        return Pose(lid.apply(local), lid.rotation * rotation)

    angles = np.linspace(0., target_angle, int(np.ceil(target_angle / 5.)) + 1)[1:]
    approach = np.asarray(approach_offset_xy)
    targets = ([grip(0., .04, approach), grip(0., .02, .35 * approach), grip(0.)] + [grip(angle) for angle in angles]
               + [grip(target_angle, .04), grip(target_angle, .09)])
    # Seed the continuous opening branch with the pregrasp found in the reach check.
    seed = (.076, .257, .023, -1.552, -.006, 1.808, .536)
    previous, waypoints = plan_joint_targets(env, targets, seed=seed)
    pull_frames_per_waypoint = round(.22 * 30)
    pull_spline = None
    if continuous_pull:
        pull_waypoints = np.asarray(waypoints[2:-2])
        times = np.arange(len(pull_waypoints)) * pull_frames_per_waypoint
        pull_spline = CubicSpline(times, pull_waypoints, axis=0, bc_type="clamped")
    pull_frame = 0
    phases = [
        ("approach", 1.4, waypoints[0], .065),
        ("approach", .65, waypoints[1], .065),
        ("descend", .6, waypoints[2], .065),
        ("grasp", .75, waypoints[2], opening),
        *[("open", .22, goal, opening) for goal in waypoints[3:-2]],
        ("hold", 1.2, waypoints[-3], opening),
        ("release", .65, waypoints[-2], .06),
        ("withdraw", .75, waypoints[-1], .065),
        ("settle", .4, waypoints[-1], .065),
        ("unassisted", 1.2, waypoints[-1], .065),
    ]
    frames = [env.state.body_q.numpy().copy()]
    old_opening = .04
    efforts = np.zeros(env.model.joint_dof_count, np.float32)
    shape_body = env.model.shape_body.numpy()
    robot_shapes = np.flatnonzero((shape_body >= 0) & (shape_body < env.lid))
    trace = []
    aborted = None
    for phase, duration, goal, gap in phases:
        count = round(duration * 30)
        for frame in range(1, count + 1):
            t = frame / count
            blend = t * t * (3. - 2. * t)
            if phase == "open" and pull_spline is not None:
                pull_frame += 1
                arm, arm_effort = pull_spline(pull_frame)
            else:
                arm = previous[0] + blend * (goal[0] - previous[0])
                arm_effort = previous[1] + blend * (goal[1] - previous[1])
            env.set_target(arm, old_opening + blend * (gap - old_opening))
            efforts[env.target_slots[:7]] = arm_effort
            env.control.joint_f.assign(efforts)
            obs = env.step(round(1. / (30 * env.dt)))
            frame_state = env.state.body_q.numpy().copy()
            if not np.isfinite(frame_state).all():
                raise RuntimeError(f"Non-finite Newton state during {phase}")
            frames.append(frame_state)
            angle = float(-np.rad2deg(env.state.joint_q.numpy()[env.lid_slot]))
            n = obs["contact_count"]
            a = env.contacts.rigid_contact_shape0.numpy()[:n]
            b = env.contacts.rigid_contact_shape1.numpy()[:n]
            pairs = np.r_[b[np.isin(a, env.lid_handle_shapes)], a[np.isin(b, env.lid_handle_shapes)]]
            fingers = sum(bool(np.any(shape_body[pairs] == finger)) for finger in env.fingers)
            lid_pairs = np.r_[b[np.isin(a, env.lid_shapes)], a[np.isin(b, env.lid_shapes)]]
            lid_contact = bool(np.isin(lid_pairs, robot_shapes).any())
            panel = env.lid_shapes[0]
            panel_pairs = np.r_[b[a == panel], a[b == panel]]
            panel_contact = bool(np.isin(panel_pairs, robot_shapes).any())
            tableware_pairs = np.r_[b[np.isin(a, env.tableware_shapes)], a[np.isin(b, env.tableware_shapes)]]
            tableware_contact = bool(np.isin(tableware_pairs, robot_shapes).any())
            sample = {"phase": phase, "angle_deg": angle, "fingers_on_handle": fingers,
                      "robot_lid_contact": lid_contact, "robot_panel_contact": panel_contact,
                      "robot_tableware_contact": tableware_contact}
            if tactile is not None:
                sample["xense_depth_mm"] = tactile.sample(obs).tolist()
            trace.append(sample)
            if phase in {"open", "hold"} and (fingers != 2 or panel_contact):
                aborted = "lid_panel_contact" if panel_contact else "lost_bilateral_handle_contact"
                break
        print(f"{phase}: {angle:.1f}°, {fingers} fingers on handle", flush=True)
        if phase == "grasp" and fingers != 2:
            aborted = "grasp_not_established"
        if phase == "grasp" and tactile is not None:
            if not all(min(row["xense_depth_mm"]) >= tactile.threshold for row in trace[-3:]):
                aborted = "xense_bilateral_grasp_not_established"
        if aborted:
            break
        previous, old_opening = goal, gap
    steady = [x for x in trace if x["phase"] == "hold"]
    min_hold = min((x["angle_deg"] for x in steady), default=None)
    bilateral = sum(x["fingers_on_handle"] == 2 for x in steady)
    released = [x for x in trace if x["phase"] == "unassisted"]
    min_released = min((x["angle_deg"] for x in released), default=None)
    contact_free = sum(not x["robot_lid_contact"] for x in released)
    pulling = [x for x in trace if x["phase"] in {"open", "hold"}]
    hold_frames = [frame for frame, sample in zip(frames[1:], trace) if sample["phase"] == "hold"]
    panel_contacts = sum(x["robot_panel_contact"] for x in pulling)
    bilateral_pull = sum(x["fingers_on_handle"] == 2 for x in pulling)
    return frames, {
        "mode": "passive_hinge_contact",
        "target_deg": target_angle, "initial_deg": 0.,
        "arm_damping_scale": env.arm_damping_scale,
        "hand_hold_drift": hand_drift(hold_frames, env.hand) if hold_frames else None,
        "hand_unassisted_drift": hand_drift(frames[-len(released):], env.hand) if released else None,
        "peak_deg": max(x["angle_deg"] for x in trace),
        "final_deg": trace[-1]["angle_deg"], "min_hold_deg": min_hold,
        "hold_s": len(steady) / 30., "bilateral_hold_frames": bilateral, "hold_frames": len(steady),
        "unassisted_s": len(released) / 30., "min_unassisted_deg": min_released,
        "unassisted_contact_free_frames": contact_free, "unassisted_frames": len(released),
        "panel_contact_frames_during_pull": panel_contacts, "bilateral_pull_frames": bilateral_pull,
        "tableware_contact_frames": sum(x["robot_tableware_contact"] for x in trace),
        "pull_frames": len(pulling),
        "abort_reason": aborted,
        "xense_grasp_gate_mm": None if tactile is None else tactile.threshold,
        "passed": (aborted is None and min_released is not None and min_released >= target_angle - 8.
                   and contact_free == len(released)),
        "trace": trace,
    }


class LidTactile:
    """FEM observations from the actual Newton gel and lid poses each step."""

    threshold = .02

    def __init__(self):
        from envs.liquid_service_scene import scene_assets
        from envs.scoop_soup.xense import ReplayTarget, XenseForPoses

        stage=scene_assets("scoop_soup")["cooker"].open()
        mesh=source_mesh(stage,"part_04/mesh_lid_handle")
        self.bridge=XenseForPoses({"lid_handle":ReplayTarget(mesh.vertices,mesh.faces)},"lid_handle")
        self.depth=[]
        self.force=[]

    def sample(self, obs):
        frames=obs["gel_frames_world"]
        gels=np.column_stack((frames[:,:3,3],Rotation.from_matrix(frames[:,:3,:3]).as_quat()))
        result=self.bridge.sample("lid_handle",obs["lid_pose_xyzw"],gels)
        depth=np.stack([pad["depth_mm"] for pad in result])
        self.depth.append(depth)
        self.force.append(np.stack([pad["force"] for pad in result]))
        return depth.reshape(2,-1).max(axis=1)

    def close(self):
        self.bridge.manager.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--angle", type=float, default=96.)
    parser.add_argument("--height", type=float, default=.005, help="Grasp point height above crossbar center, in metres.")
    parser.add_argument("--opening", type=float, default=0.)
    parser.add_argument("--roll", type=float, default=0.)
    parser.add_argument("--approach-offset-mm", type=float, nargs=2, default=(0., 0.),
                        metavar=("DX", "DY"), help="Horizontal pregrasp offset in the closed lid frame.")
    parser.add_argument("--grip-yaw", type=float, default=0., help="Yaw of the gripper in the lid frame, in degrees.")
    parser.add_argument("--continuous-pull", action="store_true", help="Use a continuous joint curve through the opening waypoints.")
    parser.add_argument("--ladle-rest", type=float, nargs=3, metavar=("X_M", "Y_M", "YAW_DEG"))
    parser.add_argument("--bowl-offset-mm", type=float, nargs=2, metavar=("DX", "DY"), default=(0., 0.))
    parser.add_argument("--arm-damping-scale", type=float, default=ARM_DAMPING_SCALE,
                        help="Scale the arm joint drive damping (1.0 reproduces the original gains).")
    parser.add_argument("--xense",action="store_true",help="Require Xense bilateral contact before starting the pull.")
    parser.add_argument("--output",type=Path)
    args = parser.parse_args()
    args.output = args.output or SCENE.parent / ("pull_lid_tactile" if args.xense else "pull_lid")
    env = CookerOpening(arm_damping_scale=args.arm_damping_scale, ladle_rest=args.ladle_rest,
                        bowl_offset_xy=np.asarray(args.bowl_offset_mm)/1000.)
    if not 0. < args.angle <= -env.stop:
        parser.error(f"--angle must be above zero and within the {-env.stop:g}° hinge limit")
    tactile = LidTactile() if args.xense else None
    try:
        frames, report = attempt(env,args.angle,args.height,args.opening,args.roll,tactile,
                                 approach_offset_xy=np.asarray(args.approach_offset_mm)/1000., grip_yaw=args.grip_yaw,
                                 continuous_pull=args.continuous_pull)
    finally:
        if tactile is not None:
            tactile.close()
    report["parameters"] = {"height": args.height, "opening": args.opening, "roll": args.roll,
                            "approach_offset_xy_mm": args.approach_offset_mm, "grip_yaw_deg": args.grip_yaw,
                            "continuous_pull": args.continuous_pull}
    args.output.mkdir(parents=True, exist_ok=True)
    if tactile is not None:
        np.savez_compressed(args.output/"xense_live.npz", depth_mm=np.stack(tactile.depth),
                            force_local=np.stack(tactile.force))
    replay = "scene.usda" if report["passed"] else "attempt.usda"
    write_replay(args.output / replay, env, frames, prop_path="/World/cooker/Source/part_04", prop_local=env.lid_local,
                 bowl_position=env.bowl_position, resting_ladle=env.ladle_rest)
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "trace"}, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
