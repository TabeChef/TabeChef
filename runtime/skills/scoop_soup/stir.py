"""Run a held-ladle stirring trial with Newton FK and the coffee Warp fluid."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

import newton
import numpy as np
from pxr import Usd, UsdGeom, Vt
from scipy.spatial.transform import Rotation
import warp as wp

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from envs.liquid_service_scene import LIQUIDS, Pose, ServiceFluid, cooker_hinge, scene_boundaries, source_mesh
from envs.skill_task.pour_tea_skill import PourTeaSkillEnvironment, _newton_mesh, _transform
from scripts.build_liquid_service_scenes import _surface_mesh, _surface_sample, _usd_matrix
from skills.scoop_soup.pickup import SCENE, plan_joint_targets, pose_of, write_replay

FPS = 15
HEAD = np.array([-.045, 0., .022])
PINCH = np.array([.09, 0., .033])
POT_CENTER_XY = (.0002, -.00034)
POT_WALL_RADIUS = .093
POT_FLOOR_Z = .058
POT_RIM_Z = .1677


def fit_stockpot_surface(points, pot_pose):
    """Clip the reconstructed meniscus to the interior below the open lip."""
    local = pot_pose.rotation.inv().apply(np.asarray(points) - pot_pose.position)
    below = local[:, 2] < POT_RIM_Z
    radial = local[below, :2] - POT_CENTER_XY
    scale = np.minimum(1., POT_WALL_RADIUS / np.maximum(np.linalg.norm(radial, axis=1), 1.e-10))
    local[below, :2] = POT_CENTER_XY + radial * scale[:, None]
    local[below, 2] = np.maximum(local[below, 2], POT_FLOOR_Z)
    return Vt.Vec3fArray.FromNumpy(pot_pose.apply(local).astype(np.float32))


@wp.kernel
def _contain_stockpot(
    previous: wp.array(dtype=wp.vec3), points: wp.array(dtype=wp.vec3),
    velocities: wp.array(dtype=wp.vec3), outside: wp.array(dtype=int), corrections: wp.array(dtype=int),
    pot_origin: wp.vec3, radius: float, floor: float, rim: float,
):
    i = wp.tid()
    start = previous[i] - pot_origin
    end = points[i] - pot_origin
    a = wp.vec2(start[0], start[1])
    b = wp.vec2(end[0], end[1])
    radial = wp.length(b)
    if outside[i] != 0:
        # A real splash may fall back through the aperture.
        if start[2] >= rim and end[2] < rim:
            t = (rim - start[2]) / (end[2] - start[2])
            if wp.length(a + t * (b - a)) <= radius:
                outside[i] = 0
        if outside[i] != 0:
            return

    if radial > radius:
        delta = b - a
        quadratic = wp.dot(delta, delta)
        t = float(0.0)
        if wp.length(a) <= radius and quadratic > 1.e-12:
            linear = wp.dot(a, delta)
            disc = linear * linear + quadratic * (radius * radius - wp.dot(a, a))
            t = wp.clamp((-linear + wp.sqrt(wp.max(disc, 0.0))) / quadratic, 0.0, 1.0)
        if start[2] + t * (end[2] - start[2]) >= rim:
            outside[i] = 1
            return
        normal = wp.vec3(b[0] / radial, b[1] / radial, 0.0)
        velocity = velocities[i]
        velocities[i] = velocity - wp.max(wp.dot(velocity, normal), 0.0) * normal
        end = wp.vec3(normal[0] * radius, normal[1] * radius, end[2])
        corrections[i] += 1

    if end[2] < floor:
        end[2] = floor
        velocity = velocities[i]
        velocity[2] = wp.max(velocity[2], 0.0)
        velocities[i] = velocity
        corrections[i] += 1
    points[i] = end + pot_origin


class StockpotFluid(ServiceFluid):
    """Keep sub-rim particles from tunneling through the thin inner-pot mesh."""

    def __init__(self, fixed, moving, liquid, dt, device, max_up_speed):
        super().__init__(fixed, moving, liquid, dt=dt, device=device)
        pot = fixed["pot"][1]
        self.pot_origin = wp.vec3(*pot.apply((*POT_CENTER_XY, 0.)))
        self.previous = wp.clone(self.q)
        self.outside = wp.zeros(self.count, dtype=int, device=self.device)
        self.wall_corrections = wp.zeros_like(self.outside)
        self.max_up_speed = max_up_speed
        self.upward_speed_limits = wp.zeros_like(self.outside)

    def step(self):
        wp.copy(self.previous, self.q)
        super().step()
        wp.launch(_contain_stockpot, dim=self.count, device=self.device, inputs=[
            self.previous, self.q, self.velocity, self.outside, self.wall_corrections,
            self.pot_origin, POT_WALL_RADIUS - .2 * self.spacing, POT_FLOOR_Z + .2 * self.spacing, POT_RIM_Z,
        ])
        wp.launch(_limit_upward_projection_velocity, dim=self.count, device=self.device, inputs=[
            self.velocity, self.upward_speed_limits, self.max_up_speed,
        ])


@wp.kernel
def _limit_upward_projection_velocity(
    velocities: wp.array(dtype=wp.vec3), limits: wp.array(dtype=int), max_up_speed: float,
):
    # A moving triangle can displace a particle several millimetres in one
    # substep. Bound the upward velocity reconstructed from that displacement.
    i = wp.tid()
    v = velocities[i]
    if v[2] > max_up_speed:
        velocities[i] = wp.vec3(v[0], v[1], max_up_speed)
        limits[i] += 1


class StirWorkspace(PourTeaSkillEnvironment):
    scene_name = "scoop_soup"
    object_name = "ladle"

    def __init__(self, *, bowl_offset_xy=(0., 0.), device="cpu", fluid=False, arm_damping_scale=1.0,
                 resting_ladle=None):
        self.bowl_offset_xy = np.asarray(bowl_offset_xy, dtype=float)
        if self.bowl_offset_xy.shape != (2,) or not np.isfinite(self.bowl_offset_xy).all():
            raise ValueError("Bowl offset must contain two finite coordinates in metres.")
        self.resting_ladle = resting_ladle
        super().__init__(device=device, fluid=fluid, arm_damping_scale=arm_damping_scale)

    def _add_objects(self, builder, assets, contact):
        self.cooker = assets["cooker"].pose()
        stage = assets["cooker"].open()
        pivot, axis, stop = cooker_hinge(stage)
        self.lid = self.cooker.turned(self.cooker.apply(pivot), self.cooker.rotation.apply(axis), np.deg2rad(stop))
        self.lid_local = UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath("/World/part_04"))
        for name, path, pose in (
            ("cooker_body", "part_00/mesh_cooker_body_shell", self.cooker),
            ("cooker_lid", "part_04/mesh_cooker_lid", self.lid),
            ("lid_handle", "part_04/mesh_lid_handle", self.lid),
        ):
            mesh = source_mesh(stage, path)
            builder.add_shape_convex_hull(-1, xform=_transform(pose), mesh=_newton_mesh(mesh.convex_hull),
                                         label=name, cfg=contact)
        bowl = assets["bowl"]
        self.bowl_position = np.asarray(bowl.position) + np.r_[self.bowl_offset_xy, 0.]
        asset = replace(bowl, position=tuple(self.bowl_position))
        mesh = source_mesh(asset.open(), "part_00/mesh_node").convex_hull
        mesh.apply_scale(asset.scale)
        builder.add_shape_convex_hull(-1, xform=_transform(asset.pose()), mesh=_newton_mesh(mesh),
                                     label="bowl", cfg=contact)
        if self.resting_ladle is not None:
            mesh = source_mesh(assets["ladle"].open(), "part_00/model").convex_hull
            builder.add_shape_convex_hull(-1, xform=_transform(self.resting_ladle), mesh=_newton_mesh(mesh),
                                         label="resting_ladle", cfg=contact)
        # Store the replay pose of the rigidly held tool. Its exact triangles
        # are driven separately as moving fluid boundaries.
        self.ladle = builder.add_body(xform=_transform(assets["ladle"].pose()), mass=.09, label="ladle")


def trajectory(env, entry_seconds, stir_seconds):
    center = env.cooker.position
    tool_rotation = Rotation.from_euler("ZY", [180., -55.], degrees=True)
    grip_rotation = Rotation.from_euler("ZY", [180., -15.], degrees=True) * Rotation.from_euler(
        "XZ", [180., 180.], degrees=True
    )
    descent = np.linspace(0., 1., round(entry_seconds * FPS) + 1)
    descent = descent**2 * (3. - 2. * descent)
    ascent = np.linspace(0., 1., round(1.2 * FPS) + 1)
    ascent = ascent**2 * (3. - 2. * ascent)
    # Finish the vertical entry at the start of the circle. A fixed wrist
    # orientation keeps the shaft clear of the rim throughout the loop.
    start_z, stir_z = .218, .106
    theta = np.linspace(0., 4. * np.pi, round(stir_seconds * FPS) + 1)[1:]
    samples = [
        *[("enter", [.016, 0., start_z + u * (stir_z - start_z)]) for u in descent],
        *[("stir", [.016 * np.cos(t), .017 * np.sin(t), stir_z]) for t in theta],
        *[("lift", [.016, 0., stir_z + u * (start_z - stir_z)]) for u in ascent[1:]],
    ]
    tools = [(phase, Pose(center + xyz - tool_rotation.apply(HEAD), tool_rotation)) for phase, xyz in samples]
    targets = [Pose(pose.apply(PINCH), grip_rotation) for _, pose in tools]
    seed = (.05, .20, .15, -1.45, .02, 1.40, .98)
    _, goals = plan_joint_targets(env, targets, seed=seed)
    return tools, [angles for angles, _ in goals]


def simulate(env, frames, phases, liquid, output, substeps, device, max_up_speed):
    fixed, moving = scene_boundaries("scoop_soup")
    lid_mesh, _ = moving.pop("lid")
    fixed["lid"] = lid_mesh, env.lid
    ladle_mesh, _ = moving["ladle"]
    moving["ladle"] = ladle_mesh, pose_of(frames[0][env.ladle])
    dt = 1. / (FPS * substeps)
    fluid = StockpotFluid(fixed, moving, liquid, dt, device, max_up_speed)
    fluid.advance_to({}, round(.25 / dt), False)

    layer = output / "fluid_and_lid.usdc"
    stage = Usd.Stage.CreateNew(str(layer.resolve()))
    stage.SetTimeCodesPerSecond(FPS)
    stage.SetFramesPerSecond(FPS)
    stage.OverridePrim("/World")
    lid = UsdGeom.Xformable(UsdGeom.Xform.Define(stage, "/World/cooker/Source/part_04"))
    lid.AddTransformOp().Set(env.lid_local * _usd_matrix(env.lid) * _usd_matrix(env.cooker).GetInverse())
    surface = _surface_mesh(stage, "scoop_soup", liquid.color)
    inside_reference = None
    peak_motion = 0.
    peak_outside = 0
    peak_tunneled = 0
    peak_above_rim = 0
    for i, (body, phase) in enumerate(zip(frames, phases)):
        if i:
            fluid.advance_to({"ladle": pose_of(body[env.ladle])}, substeps, True)
        q = fluid.q.numpy().copy()
        if not np.isfinite(q).all():
            raise RuntimeError(f"Non-finite liquid state at frame {i}")
        _surface_sample(surface, q, liquid.spacing, i, "scoop_soup")
        if phase == "enter":
            inside_reference = q
        if inside_reference is not None and phase == "stir":
            peak_motion = max(peak_motion, float(np.percentile(np.linalg.norm(q[:, :2] - inside_reference[:, :2], axis=1), 95)))
        local = env.cooker.rotation.inv().apply(q - env.cooker.position)
        outside = (np.linalg.norm(local[:, :2] - POT_CENTER_XY, axis=1) > .098) | (local[:, 2] < .05)
        escaped = fluid.outside.numpy() != 0
        if not outside.any():
            # Marching cubes widens the surface by part of a grid cell.
            # Preserve the geometry of any genuine out-of-pot droplets.
            points = surface[0]
            fitted = fit_stockpot_surface(points.Get(Usd.TimeCode(i)), env.cooker)
            points.Set(fitted, i)
            if i == 0:
                points.Set(fitted)
        peak_tunneled = max(peak_tunneled, int((outside & ~escaped).sum()))
        peak_outside = max(peak_outside, int(outside.sum()))
        peak_above_rim = max(peak_above_rim, int((local[:, 2] > .168).sum()))
        if i % 6 == 0:
            print(f"Fluid frame {i}/{len(frames) - 1}, outside pot: {outside.sum()}", flush=True)
    stage.GetRootLayer().Save()
    corrections = fluid.wall_corrections.numpy()
    return layer, {"particles": int(fluid.count), "peak_particles_outside_pot": peak_outside,
                   "peak_tunneled_particles": peak_tunneled,
                   "wall_floor_correction_events": int(corrections.sum()),
                   "distinct_particles_corrected": int(np.count_nonzero(corrections)),
                   "upward_velocity_limit_m_s": max_up_speed,
                   "upward_velocity_limit_events": int(fluid.upward_speed_limits.numpy().sum()),
                   "peak_particles_above_rim": peak_above_rim, "fluid_step_s": dt,
                   "stir_peak_p95_particle_xy_travel_m": peak_motion}


def run(output, viscosity, spacing, substeps, device, entry_seconds, stir_seconds, fill_depth, max_up_speed):
    env = StirWorkspace()
    tools, goals = trajectory(env, entry_seconds, stir_seconds)
    _, moving = scene_boundaries("scoop_soup")
    vertices = moving["ladle"][0].convex_hull.vertices
    q = wp.clone(env.model.joint_q)
    coords = q.numpy().copy()
    coords[env.q_slots[-2:]] = .009
    frames = []
    head_heights = []
    minimum_clearance = np.inf
    contact_frames = []
    robot_shapes = env.model.shape_body.numpy() >= 0
    for i, ((phase, nominal), angles) in enumerate(zip(tools, goals)):
        coords[env.q_slots[:7]] = angles
        q.assign(coords)
        newton.eval_fk(env.model, q, env.model.joint_qd, env.state)
        env.pipeline.collide(env.state, env.contacts)
        n = int(env.contacts.rigid_contact_count.numpy()[0])
        a = env.contacts.rigid_contact_shape0.numpy()[:n]
        b = env.contacts.rigid_contact_shape1.numpy()[:n]
        if np.any(robot_shapes[a] ^ robot_shapes[b]):
            pairs = [(env.model.shape_label[x], env.model.shape_label[y]) for x, y in zip(a,b)
                     if robot_shapes[x] != robot_shapes[y]]
            contact_frames.append((i, pairs))
        bodies = env.state.body_q.numpy().copy()
        hand = pose_of(bodies[env.hand])
        if not frames:
            hand_to_ladle = hand.rotation.inv() * nominal.rotation
            ladle_offset = hand.rotation.inv().apply(nominal.position - hand.position)
        ladle = Pose(hand.apply(ladle_offset), hand.rotation * hand_to_ladle)
        bodies[env.ladle] = np.r_[ladle.position, ladle.rotation.as_quat()]
        local = env.cooker.rotation.inv().apply(ladle.apply(vertices) - env.cooker.position)
        inside_height = local[:, 2] <= .168
        if inside_height.any():
            wall = .093 - np.linalg.norm(local[inside_height, :2], axis=1).max()
            bottom = local[:, 2].min() - .061
            minimum_clearance = min(minimum_clearance, wall, bottom)
        if phase == "stir":
            head_heights.append(float(ladle.apply(HEAD)[2]))
        frames.append(bodies)
    print(f"Ladle-to-pot geometric clearance: {minimum_clearance*1000:.1f} mm", flush=True)
    print(f"Arm-to-environment contact candidates: {len(contact_frames)} frames", flush=True)
    if contact_frames:
        print(contact_frames[:2], flush=True)
    if minimum_clearance <= 0 or contact_frames:
        raise RuntimeError("Stirring preflight found interference")
    output.mkdir(parents=True, exist_ok=True)
    nominal_liquid = LIQUIDS["scoop_soup"]
    cx, cy, cz = nominal_liquid.center
    liquid = replace(nominal_liquid, viscosity=viscosity, spacing=spacing, depth=fill_depth,
                     center=(cx, cy, cz - .5 * (nominal_liquid.depth - fill_depth)))
    layer, fluid_metrics = simulate(env, frames, [phase for phase, _ in tools], liquid, output, substeps, device,
                                    max_up_speed)
    write_replay(output / "scene.usda", env, frames, fps=FPS, extra_layers=(layer,))
    report = {"mode": "Newton FK and rigid held-tool pose with one-way Warp PBF",
              "fluid_device": str(wp.get_device(device)), "fluid_device_name": wp.get_device(device).name,
              "viscosity_xsph": viscosity, "particle_spacing_m": spacing, "cycles": 2,
              "entry_duration_s": entry_seconds, "initial_fill_depth_m": fill_depth,
              "stir_duration_s": len(head_heights) / FPS,
              "stir_head_center_z_m": [min(head_heights), max(head_heights)],
              "conservative_ladle_to_pot_clearance_m": float(minimum_clearance),
              "arm_environment_contact_candidate_frames": len(contact_frames), **fluid_metrics}
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--viscosity", type=float, default=.24)
    parser.add_argument("--spacing", type=float, default=.0065)
    parser.add_argument("--substeps", type=int, default=30)
    parser.add_argument("--device", default="cpu", help="Warp fluid device, e.g. cuda:0. Newton FK runs on CPU.")
    parser.add_argument("--entry-seconds", type=float, default=1.6)
    parser.add_argument("--stir-seconds", type=float, default=3.6)
    parser.add_argument("--fill-depth", type=float, default=LIQUIDS["scoop_soup"].depth)
    parser.add_argument("--max-up-speed", type=float, default=.45)
    parser.add_argument("--output", type=Path, default=SCENE.parent / "stir")
    args = parser.parse_args()
    if not 0. <= args.viscosity <= 1.:
        parser.error("--viscosity must lie between zero and one")
    if not .003 <= args.spacing <= .010 or args.substeps < 20:
        parser.error("Use a spacing between .003 and .010 m and at least 20 substeps per frame")
    if not .025 <= args.fill_depth <= .073 or not .4 <= args.entry_seconds <= 10 or not 1. <= args.stir_seconds <= 20:
        parser.error("Use a fill depth from .025 to .073 m, an entry from .4 to 10 s, and a stir from 1 to 20 s")
    if not .1 <= args.max_up_speed <= 3.:
        parser.error("Use an upward speed limit from .1 to 3 m/s")
    run(args.output, args.viscosity, args.spacing, args.substeps, args.device,
        args.entry_seconds, args.stir_seconds, args.fill_depth, args.max_up_speed)


if __name__ == "__main__":
    main()
