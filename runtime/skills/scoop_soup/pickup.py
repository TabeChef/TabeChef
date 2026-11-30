"""Run the ScoopSoup ladle pickup with contact-driven Newton dynamics."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
import newton
from pxr import Usd
import warp as wp
import trimesh

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from envs.franka_home import ARM_HOME_RAD
from envs.liquid_service_scene import Pose, scene_assets, source_mesh
from envs.skill_task.pour_tea_skill import PourTeaSkillEnvironment, _newton_mesh, _transform

SCENE = ROOT / "assets/scenes/scoop_soup_replay/robot_scene.usda"


class LadlePickup(PourTeaSkillEnvironment):
    scene_name = "scoop_soup"
    object_name = "ladle"

    def __init__(self, *, arm_damping_scale=1.0):
        super().__init__(arm_damping_scale=arm_damping_scale)
        self.dt = 1 / 4800

    def _add_objects(self, builder, assets, contact):
        for dof in self.target_slots:
            builder.joint_limit_ke[dof] = 600.
            builder.joint_limit_kd[dof] = 4.
        for dof in self.target_slots[-2:]:
            builder.joint_target_ke[dof] = 1600.
            builder.joint_target_kd[dof] = 5.
        # Use separate convex proxies for the ladle bowl and handle. The shut cooker
        # and bowl are stationary obstacles during this skill.
        for name, paths in {
            "cooker": ("part_02/mesh_inner_pot", "part_04/mesh_cooker_lid"),
            "bowl": ("part_00/mesh_node",),
        }.items():
            asset = assets[name]
            stage = asset.open()
            for path in paths:
                mesh = source_mesh(stage, path).convex_hull
                mesh.apply_scale(asset.scale)
                builder.add_shape_convex_hull(-1, xform=_transform(asset.pose()),
                                             mesh=_newton_mesh(mesh), label=name, cfg=contact)
        asset = assets["ladle"]
        source = source_mesh(asset.open(), "part_00/model")
        vertices = source.vertices
        mass = .09
        inertia = source.moment_inertia * (mass / source.volume)
        self.ladle = builder.add_body(
            xform=_transform(asset.pose()), mass=mass, com=wp.vec3(*source.center_mass),
            inertia=wp.mat33(*inertia.ravel()), lock_inertia=True, label="ladle",
        )
        material = newton.ModelBuilder.ShapeConfig(mu=.95)
        for name, mask in (("head", vertices[:, 0] < .028), ("handle", vertices[:, 0] > .024)):
            mesh = trimesh.convex.convex_hull(vertices[mask])
            builder.add_shape_convex_hull(self.ladle, mesh=_newton_mesh(mesh), label=f"ladle/{name}", cfg=material)
        for i, body in enumerate(builder.shape_body):
            builder.shape_material_ke[i] = 4800.
            builder.shape_material_kd[i] = 4.
            builder.shape_material_kf[i] = 8.
            if body in self.fingers:
                builder.shape_material_kf[i] = 240.
                builder.shape_material_mu[i] = 1.1


def pose_of(row):
    return Pose(row[:3], Rotation.from_quat(row[3:]))


def hand_drift(frames, hand):
    poses = np.asarray(frames)[:, hand]
    displacement = np.linalg.norm(poses[:, :3] - poses[0, :3], axis=1)
    rotations = Rotation.from_quat(poses[:, 3:])
    return dict(max_translation_mm=float(displacement.max()*1000.),
                max_rotation_deg=float(np.rad2deg((rotations[0].inv()*rotations).magnitude().max())))


def plan(env, contact_z_offset, grip_x, lift_height, roll):
    ladle = scene_assets("scoop_soup")["ladle"].pose()
    grasp = ladle.apply([grip_x, 0., .034]) + [0., 0., contact_z_offset]
    align = ladle.rotation * Rotation.from_euler("XZ", [180., 180.], degrees=True)
    align *= Rotation.from_euler("x", roll, degrees=True)
    heights = (.15, .065, .025, 0., .025, .075, lift_height)
    targets = (Pose(grasp + [0., 0., height], align) for height in heights)
    return plan_joint_targets(env, targets)


def plan_joint_targets(env, targets, seed=ARM_HOME_RAD):
    state, q = env.model.state(), wp.clone(env.model.joint_q)
    values = q.numpy()
    arm_slots = env.q_slots[:7]
    initial = env.observe()
    hand = pose_of(initial["hand_pose_xyzw"])
    gel_center = initial["gel_frames_world"][:, :3, 3].mean(0)
    tcp = hand.rotation.inv().apply(gel_center - hand.position)
    lower, upper = env.limits[:7].T
    object_id = getattr(env, env.object_name)
    com = env.model.body_com.numpy()[:object_id]
    mass = env.model.body_mass.numpy()[:object_id]
    x = np.array(seed)
    delta = np.eye(7) * .0005

    def fk(joints):
        values[arm_slots] = joints
        q.assign(values)
        newton.eval_fk(env.model, q, env.model.joint_qd, state)
        return state.body_q.numpy()

    def energy(joints):
        links = fk(joints)[:object_id]
        z = (links[:, :3] + Rotation.from_quat(links[:, 3:]).apply(com))[:, 2]
        return 9.81 * mass @ z

    def gravity(joints):
        return np.array([(energy(joints + d) - energy(joints - d)) / .001 for d in delta])

    waypoints = []
    for index, target in enumerate(targets):

        def error(joints):
            current = pose_of(fk(joints)[env.hand])
            return np.r_[current.apply(tcp) - target.position,
                         .12 * (target.rotation.inv() * current.rotation).as_rotvec()]

        def jacobian(joints):
            return np.stack([(error(joints + d) - error(joints - d)) / .001 for d in delta], axis=1)

        result = least_squares(error, x, jac=jacobian, bounds=(lower + .005, upper - .005), max_nfev=100)
        if np.linalg.norm(result.fun[:3]) > .002 or np.linalg.norm(result.fun[3:]) > .004:
            raise RuntimeError(f"Waypoint {index} missed IK target: {result.fun}")
        x = result.x
        waypoints.append((x, gravity(x)))
    return (np.array(ARM_HOME_RAD), gravity(np.array(ARM_HOME_RAD))), waypoints


def run(env, offset, opening, grip_x, lift_height, roll):
    previous, waypoints = plan(env, offset, grip_x, lift_height, roll)
    steps = [
        ("approach", 1.2, waypoints[0], .065),
        ("approach", .55, waypoints[1], .065),
        ("approach", .42, waypoints[2], .065),
        ("descend", .58, waypoints[3], .065),
        ("grasp", .8, waypoints[3], opening),
        ("lift", .6, waypoints[4], opening),
        ("lift", .6, waypoints[5], opening),
        ("lift", 1.25, waypoints[6], opening),
        ("settle", 4., waypoints[6], opening),
        ("hold", 2., waypoints[6], opening),
    ]
    frames = [env.state.body_q.numpy().copy()]
    start = frames[0][env.ladle].copy()
    old_gap = .04
    hold = []
    bilateral = 0
    for phase, duration, goal, gap in steps:
        count = round(duration * 30)
        for i in range(count):
            t = (i + 1) / count
            blend = t * t * (3 - 2 * t)
            env.set_target(previous[0] + blend * (goal[0] - previous[0]), old_gap + blend * (gap - old_gap))
            effort = np.zeros(env.model.joint_dof_count, np.float32)
            effort[env.target_slots[:7]] = previous[1] + blend * (goal[1] - previous[1])
            env.control.joint_f.assign(effort)
            obs = env.step(round(1 / (30 * env.dt)))
            body = env.state.body_q.numpy().copy()
            frames.append(body)
            if phase == "hold":
                hand, ladle = pose_of(obs["hand_pose_xyzw"]), pose_of(obs["ladle_pose_xyzw"])
                hold.append(np.r_[hand.rotation.inv().apply(ladle.position - hand.position),
                                  (hand.rotation.inv() * ladle.rotation).as_quat()])
                n = obs["contact_count"]
                shape_body = env.model.shape_body.numpy()
                a = shape_body[env.contacts.rigid_contact_shape0.numpy()[:n]]
                b = shape_body[env.contacts.rigid_contact_shape1.numpy()[:n]]
                bilateral += all(np.any(((a == finger) & (b == env.ladle)) |
                                       ((b == finger) & (a == env.ladle))) for finger in env.fingers)
        print(phase, np.round(body[env.ladle, :3] - start[:3], 4), obs["joints_rad_or_m"][-2:].round(4), flush=True)
        previous, old_gap = goal, gap
    hold = np.asarray(hold)
    drift = np.linalg.norm(hold[:, :3] - hold[0, :3], axis=1).max()
    rotation = (Rotation.from_quat(hold[0, 3:]).inv() * Rotation.from_quat(hold[:, 3:])).magnitude().max()
    samples = np.array(frames[-len(hold):])[:, env.ladle]
    asset = scene_assets("scoop_soup")["ladle"]
    vertices = source_mesh(asset.open(), "part_00/model").convex_hull.vertices
    clearance = min(pose_of(row).apply(vertices)[:, 2].min() for row in samples)
    report = dict(min_lift_m=float((samples[:, 2] - start[2]).min()), min_table_clearance_m=float(clearance),
                  hold_s=len(hold) / 30, max_slip_m=float(drift),
                  max_rotation_deg=float(np.rad2deg(rotation)), bilateral_contact_frames=bilateral,
                  hold_frames=len(hold), hand_hold_drift=hand_drift(frames[-len(hold):], env.hand),
                  arm_damping_scale=env.arm_damping_scale)
    report["passed"] = bool(clearance >= .025 and drift <= .007 and rotation <= np.deg2rad(6) and bilateral >= .9 * len(hold))
    return frames, report


def write_replay(path, env, frames, *, prop_path="/World/ladle", prop_local=None, fps=30, extra_layers=(),
                 bowl_position=None, resting_ladle=None):
    import os
    from pxr import Gf, UsdGeom
    from scripts.build_liquid_service_scenes import _usd_matrix

    stage = Usd.Stage.CreateNew(str(path.resolve()))
    stage.GetRootLayer().subLayerPaths = [os.path.relpath(layer, path.parent) for layer in (*extra_layers, SCENE)]
    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(len(frames) - 1)
    stage.SetFramesPerSecond(fps)
    stage.SetTimeCodesPerSecond(fps)
    if bowl_position is not None:
        bowl = UsdGeom.Xformable(stage.GetPrimAtPath("/World/bowl"))
        matrix = bowl.GetLocalTransformation()
        matrix.SetTranslateOnly(Gf.Vec3d(*bowl_position))
        bowl.MakeMatrixXform().Set(matrix)
    if resting_ladle is not None:
        ladle = UsdGeom.Xformable(stage.GetPrimAtPath("/World/ladle"))
        ladle.MakeMatrixXform().Set(_usd_matrix(resting_ladle))
    links = [(i, label) for i, label in enumerate(env.model.body_label) if label.startswith("/panda/")]
    links.sort(key=lambda item: item[1].count("/"))
    ops = []
    for i, label in links:
        prim = stage.GetPrimAtPath("/World/Franka/Source" + label.removeprefix("/panda"))
        ops.append((i, UsdGeom.Xformable(prim).MakeMatrixXform(), prim.GetParent()))
    prim = stage.GetPrimAtPath(prop_path)
    prop = UsdGeom.Xformable(prim).MakeMatrixXform()
    local = Gf.Matrix4d(1.) if prop_local is None else prop_local
    object_id = getattr(env, env.object_name)
    for frame, bodies in enumerate(frames):
        for i, op, parent in ops:
            cache = UsdGeom.XformCache(frame)
            op.Set(_usd_matrix(pose_of(bodies[i])) * cache.GetLocalToWorldTransform(parent).GetInverse(), frame)
        parent = UsdGeom.XformCache(frame).GetLocalToWorldTransform(prim.GetParent())
        prop.Set(local * _usd_matrix(pose_of(bodies[object_id])) * parent.GetInverse(), frame)
    stage.GetRootLayer().Save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offset", type=float, default=-.005)
    parser.add_argument("--opening", type=float, default=.006)
    parser.add_argument("--grip-x", type=float, default=.052, help="Grasp point along the ladle handle, in asset metres.")
    parser.add_argument("--lift-height", type=float, default=.24, help="Vertical gripper travel in metres.")
    parser.add_argument("--roll", type=float, default=0., help="Gripper roll about the handle axis in degrees.")
    parser.add_argument("--arm-damping-scale", type=float, default=1.0,
                        help="Scale the arm joint drive damping (1.0 reproduces the original gains).")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/liquid_service/kitchen_franka/scoop_soup/pickup")
    args = parser.parse_args()
    env = LadlePickup(arm_damping_scale=args.arm_damping_scale)
    frames, report = run(env, args.offset, args.opening, args.grip_x, args.lift_height, args.roll)
    report["parameters"] = {key: getattr(args, key) for key in ("offset", "opening", "grip_x", "lift_height", "roll")}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    write_replay(args.output / ("scene.usda" if report["passed"] else "attempt.usda"), env, frames)
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
