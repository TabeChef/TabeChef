"""Meter rice soup from the open cooker into the bowl with a held ladle."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

import newton
import numpy as np
from pxr import Usd, UsdGeom, Vt
from scipy.ndimage import binary_erosion, gaussian_filter1d, label
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation
import warp as wp

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from envs.liquid_service_motion import RECEIVERS
from envs.liquid_service_scene import LIQUIDS, Pose, initial_particles, scene_assets, source_mesh
from scripts.build_liquid_service_scenes import _surface_mesh, _usd_matrix
from skills.scoop_soup.pickup import SCENE, pose_of, write_replay
from skills.scoop_soup.stir import (
    HEAD, POT_CENTER_XY, POT_FLOOR_Z, POT_RIM_Z, POT_WALL_RADIUS, StirWorkspace,
)

FPS = 15
CARRY_PITCH = -35.
PINCH = np.array([.151, 0., .034])
STOCK_SPACING = .0065
POT_AREA = np.pi * .0917**2
BOWL_FREEBOARD = .004
PITCH_FRAME = Rotation.from_euler("y", CARRY_PITCH, degrees=True)
FINAL_SCOOP_RANGE_ML = (22.4, 67.1)
BOWL_X_RANGE_MM = (-20., 20.)
BOWL_Y_RANGE_MM = (0., 20.)
CENTER_TOLERANCE_M = .010
POT_SURFACE_VERTICES = 40
LADLE_SURFACE_VERTICES = 64


class LadleCavity:
    """Estimate the inner basin and its lowest outlet from the actual ladle mesh."""

    def __init__(self, mesh, spacing=.0015):
        import open3d as o3d

        mesh_points = PITCH_FRAME.apply(mesh.vertices)
        ray_scene = o3d.t.geometry.RaycastingScene(nthreads=4)
        ray_scene.add_triangles(o3d.core.Tensor(mesh_points.astype(np.float32)),
                                o3d.core.Tensor(mesh.faces.astype(np.uint32)))
        x, y = np.meshgrid(np.arange(-.111, .04, spacing), np.arange(-.059, .059, spacing), indexing="ij")
        zeros = np.zeros_like(x)
        rays = np.stack([x, y, zeros + .15, zeros, zeros, zeros - 1.], axis=-1).astype(np.float32)
        floor = .15 - ray_scene.cast_rays(o3d.core.Tensor(rays), nthreads=4)["t_hit"].numpy()
        seed_x = PITCH_FRAME.apply([-.045, 0., .01])[0]
        seed = np.unravel_index(((x - seed_x)**2 + y**2).argmin(), x.shape)
        basin = None
        for level in np.arange(floor[seed] + .0007, floor[seed] + .065, .0005):
            groups, _ = label(floor < level)
            mask = groups == groups[seed]
            if mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any():
                break
            basin, lip = mask, level
        if basin is None:
            raise RuntimeError("The ladle mesh has no closed basin in the carrying attitude.")
        xs, ys, bottom = x[basin], y[basin], floor[basin]
        sample_z = np.arange(bottom.min() + spacing / 2, lip, spacing)
        column, level = np.where(sample_z[None, :] >= bottom[:, None])
        fill = np.column_stack([xs[column], ys[column], sample_z[level]])
        boundary = basin & ~binary_erosion(basin)
        rim = np.column_stack([x[boundary], y[boundary], np.full(boundary.sum(), lip)])
        self.voxels = PITCH_FRAME.inv().apply(fill)
        self.rim = PITCH_FRAME.inv().apply(rim)
        self.voxel_volume = spacing**3
        self.spacing = spacing

    def liquid(self, pose, volume, up=None):
        voxels, rim = pose.apply(self.voxels), pose.apply(self.rim)
        up = np.array([0., 0., 1.]) if up is None else up
        heights = np.dot(voxels, up)
        lip = rim[np.argmin(np.dot(rim, up))]
        capacity = (heights <= np.dot(lip, up) - .0004).sum() * self.voxel_volume
        if volume <= 1.e-10:
            return capacity, lip, np.empty((0, 3))
        index = min(len(heights)-1, max(0, int(np.ceil(volume / self.voxel_volume))-1))
        level = float(np.partition(heights, index)[index])
        points = voxels[np.abs(heights - level) <= self.spacing]
        points[:, 2] = level
        return capacity, lip, points


class Bowl:
    def __init__(self, center):
        self.center = center
        _, h, r = RECEIVERS["scoop_soup"]
        self.z = np.linspace(h[0], h[-1], 1025)
        self.r = np.interp(self.z, h, r)
        areas = np.pi * self.r**2
        self.volume = np.r_[0., np.cumsum(np.diff(self.z) * (areas[1:] + areas[:-1]) / 2)]
        self.rim_z = self.center[2] + self.z[-1]
        self.target = float(np.interp(self.z[-1] - BOWL_FREEBOARD, self.z, self.volume))

    def surface(self, volume):
        z = np.interp(volume, self.volume, self.z)
        return self.center[2] + z, float(np.interp(z, self.z, self.r))


def tool_pose(center, yaw=180., pitch=CARRY_PITCH, roll=0.):
    rotation = Rotation.from_euler("ZYX", [yaw, pitch, roll], degrees=True)
    return Pose(np.asarray(center) - rotation.apply(HEAD), rotation)


def segments(bowl, cooker, scoop_z, entry_z, dose_ratio, pour_yaw=165., pour_roll=90.):
    pot = cooker.position
    bowl_center = bowl.center + [0., -.016, .143]
    bowl_above = bowl.center + [0., -.016, .225]
    pot_above = pot + [.020, 0., .225]
    return [
        ("line_up", .55, pot_above, 200., -55., 0.),
        ("enter", .85, pot + [.020, 0., entry_z], 200., -55., 0.),
        ("level_in_pot", .60, pot + [.020, 0., entry_z], 200., CARRY_PITCH, 0.),
        ("scoop", .55, pot + [.020, 0., scoop_z], 200., CARRY_PITCH, 0.),
        ("lift", 1., pot_above, 200., CARRY_PITCH, 0.),
        ("carry", 2.4, bowl_above, pour_yaw, CARRY_PITCH, 0.),
        ("lower_to_bowl", .70, bowl_center, pour_yaw, CARRY_PITCH, 0.),
        ("pour", 1.30 + .55 * dose_ratio, bowl_center, pour_yaw, CARRY_PITCH, pour_roll),
        ("drain", .35 + .20 * dose_ratio, bowl_center, pour_yaw, CARRY_PITCH, pour_roll),
        ("level_over_bowl", .80, bowl_above, pour_yaw, CARRY_PITCH, 0.),
        ("return", 1.25, pot + [.016, 0., .218], 180., -55., 0.),
    ]


class Frames:
    """Kinematic Franka replay with the same constant grip as the stir trial."""

    def __init__(self, env, *, center_posture=False):
        self.env = env
        self.q = wp.clone(env.model.joint_q)
        self.coords = self.q.numpy().copy()
        self.coords[env.q_slots[-2:]] = .013
        self.joints = np.array([.05, .202, .147, -1.454, .022, 1.397, .984])
        obs = env.observe()
        hand = pose_of(obs["hand_pose_xyzw"])
        self.tcp = hand.rotation.inv().apply(obs["gel_frames_world"][:, :3, 3].mean(0) - hand.position)
        r0 = Rotation.from_euler("ZY", [180., -55.], degrees=True)
        grip0 = Rotation.from_euler("ZY", [180., -15.], degrees=True) * Rotation.from_euler(
            "XZ", [180., 180.], degrees=True)
        self.grip = r0.inv() * grip0
        self.ladle_offset = self.grip.inv().apply(PINCH) * -1. + self.tcp
        self.delta = .0005 * np.eye(7)
        self.lower, self.upper = env.limits[:7].T
        self.center_posture = center_posture
        self.shapes = env.model.shape_body.numpy() >= 0

    def forward(self, joints):
        self.coords[self.env.q_slots[:7]] = joints
        self.q.assign(self.coords)
        newton.eval_fk(self.env.model, self.q, self.env.model.joint_qd, self.env.state)
        return pose_of(self.env.state.body_q.numpy()[self.env.hand])

    def add(self, goal):
        target = goal.apply(PINCH)
        rotation = goal.rotation * self.grip

        def error(joints):
            hand = self.forward(joints)
            return np.r_[hand.apply(self.tcp) - target, .13 * (rotation.inv() * hand.rotation).as_rotvec()]

        def residual(joints):
            pose_error = error(joints)
            if not self.center_posture:
                return pose_error
            midpoint = (self.lower + self.upper) / 2.
            return np.r_[pose_error, .005 * (joints - midpoint), .010 * (joints - self.joints)]

        def jac(joints):
            return np.stack([(residual(joints+d)-residual(joints-d))/.001 for d in self.delta], axis=1)

        fit = least_squares(residual, self.joints, jac=jac, bounds=(self.lower+.005, self.upper-.005),
                            max_nfev=95, gtol=1.e-6)
        pose_error = fit.fun[:6]
        if np.linalg.norm(pose_error[:3]) > .0035 or np.linalg.norm(pose_error[3:]) > .005:
            raise RuntimeError(f"Serving pose IK missed target {target.round(3)}: {pose_error}")
        self.joints = fit.x
        hand = self.forward(self.joints)
        actual = Pose(hand.apply(self.ladle_offset), hand.rotation * self.grip.inv())
        self.env.pipeline.collide(self.env.state, self.env.contacts)
        n = int(self.env.contacts.rigid_contact_count.numpy()[0])
        a = self.env.contacts.rigid_contact_shape0.numpy()[:n]
        b = self.env.contacts.rigid_contact_shape1.numpy()[:n]
        pairs = [[self.env.model.shape_label[i], self.env.model.shape_label[j]] for i,j in zip(a,b)
                 if self.shapes[i] != self.shapes[j]]
        bodies = self.env.state.body_q.numpy().copy()
        bodies[self.env.ladle] = np.r_[actual.position, actual.rotation.as_quat()]
        return bodies, actual, pairs


def disc(center, radius, segments=40):
    theta = np.arange(segments) * (2 * np.pi / segments)
    ring = np.column_stack([radius*np.cos(theta), radius*np.sin(theta), np.zeros(segments)]) + center
    return ring, np.array([(0, i, i+1) for i in range(1, segments-1)], dtype=np.int32)


def meniscus(points, heading):
    if len(points) < 3:
        return np.empty((0,3)), np.empty((0,3), np.int32)
    try:
        hull = ConvexHull(points[:, :2])
    except QhullError:
        return np.empty((0,3)), np.empty((0,3), np.int32)
    center = points[hull.vertices, :2].mean(axis=0)
    # Sample a fixed-size ring so vertex indices remain stable as the hull changes.
    angles = heading + np.arange(LADLE_SURFACE_VERTICES) * (2*np.pi / LADLE_SURFACE_VERTICES)
    directions = np.column_stack((np.cos(angles), np.sin(angles)))
    normals, offsets = hull.equations[:, :2], hull.equations[:, 2]
    outward = directions @ normals.T
    radii = np.full_like(outward, np.inf)
    np.divide(-(normals @ center + offsets), outward, out=radii, where=outward > 1.e-12)
    ring = center + directions * radii.min(axis=1)[:, None]
    vertices = np.column_stack((ring, np.full(len(ring), points[0, 2])))
    _, faces = disc((0., 0., 0.), 1., segments=LADLE_SURFACE_VERTICES)
    return vertices, faces


class LadleLiquidSurface:
    def __init__(self, cavity):
        self.cavity = cavity
        self.rest_vertices = None
        self.faces = None
        self.tilt_frames = 0

    def sample(self, pose, volume, phase):
        if volume <= 1.e-10:
            self.rest_vertices = self.faces = None
            self.tilt_frames = 0
            return None
        tilting = phase in {"pour", "drain"}
        if self.rest_vertices is None or tilting:
            axis = pose.rotation.apply([1., 0., 0.])
            _, _, water = self.cavity.liquid(pose, volume)
            points, faces = meniscus(water, np.arctan2(axis[1], axis[0]))
            if not len(points):
                return None
            if tilting:
                self.tilt_frames += 1
                if self.rest_vertices is not None and self.tilt_frames < 3:
                    previous = pose.apply(self.rest_vertices)
                    previous[:, 2] = previous[:, 2].mean()
                    t = self.tilt_frames / 3.
                    blend = t*t*(3. - 2.*t)
                    points = (1. - blend) * previous + blend * points
                return points, faces
            self.rest_vertices = pose.rotation.inv().apply(points - pose.position)
            self.faces = faces
        points = pose.apply(self.rest_vertices)
        points[:, 2] = points[:, 2].mean()
        return points, self.faces


def stream_flight(lip, head, bowl, volume):
    landing_z, _ = bowl.surface(volume)
    fall = max(.002, lip[2] - landing_z)
    duration = np.sqrt(2. * fall / 9.81)
    lateral = lip[:2] - head[:2]
    launch = .045 * lateral / max(np.linalg.norm(lateral), 1.e-8)
    return launch, duration


def aim_pour(cavity, bowl, position, carried, filled, frames, yaw, pitch, roll):
    """Translate each tilt pose so the modelled stream lands on the bowl axis."""
    offsets, pouring = [], []
    for frame in range(1, frames + 1):
        t = frame / frames
        pose = tool_pose(position, yaw, pitch, roll * t*t*(3. - 2.*t))
        capacity, lip, _ = cavity.liquid(pose, 0.)
        volume = max(0., carried - capacity)
        if volume > 1.e-10:
            launch, duration = stream_flight(lip, pose.apply(HEAD), bowl, filled)
            offsets.append(bowl.center[:2] - (lip[:2] + launch * duration))
            pouring.append(frame - 1)
            carried -= volume
            filled += volume
    if not offsets:
        raise RuntimeError("No flowing frames in the planned tilt.")
    offsets = np.asarray(offsets)
    path = np.stack([np.interp(np.arange(frames), pouring, axis) for axis in offsets.T], axis=1)
    return gaussian_filter1d(path, .65, axis=0, mode="nearest")


def stream_path(lip, head, bowl, volume, flow):
    launch, duration = stream_flight(lip, head, bowl, volume)
    t = np.linspace(0., duration, 12)
    xy = lip[:2] + t[:, None] * launch
    xyz = np.column_stack([xy, lip[2] - 4.905 * t**2])
    # Read both the stream's aperture crossing and its actual landing point.
    rim_time = np.sqrt(max(0., 2. * (lip[2] - bowl.rim_z) / 9.81))
    rim_xy = lip[:2] + launch * rim_time
    r = np.sqrt(flow / (np.pi * np.maximum(.20, 9.81*t)))
    r = np.minimum(r, .009)
    rim_radius = float(np.interp(rim_time,t,r))
    margin = bowl.r[-1] - np.linalg.norm(rim_xy-bowl.center[:2]) - rim_radius
    landing_radius = bowl.surface(volume + flow/FPS)[1]
    landing_error = np.linalg.norm(xy[-1] - bowl.center[:2])
    caught = margin >= 0. and landing_error + r[-1] <= landing_radius
    theta = np.arange(10) * (2*np.pi/10)
    offset = np.column_stack([np.cos(theta),np.sin(theta),np.zeros(10)])
    vertices = (xyz[:,None,:] + r[:,None,None]*offset[None,:,:]).reshape(-1,3)
    faces = []
    for k in range(len(t)-1):
        for j in range(10):
            a,b = k*10+j,k*10+(j+1)%10
            faces.extend(((a,b,a+10),(b,b+10,a+10)))
    return caught, margin, landing_error, (vertices, np.asarray(faces,np.int32))


def smooth_pot_drawdown(heights):
    """Ease the rendered pot level down as the loaded ladle leaves the soup."""
    displayed = np.array(heights, dtype=float, copy=True)
    events = np.flatnonzero(np.diff(displayed) < -1.e-8) + 1
    stops = np.r_[events[1:], len(displayed)]
    for start, stop in zip(events, stops):
        end = min(start + round(.55 * FPS), stop - 1)
        if end > start:
            t = np.linspace(0., 1., end - start + 1)
            ease = t*t*(3. - 2.*t)
            displayed[start:end+1] = heights[start-1] + ease * (heights[start]-heights[start-1])
    return displayed


def write_fluid(path, env, records, phases, bowl, cavity):
    stage = Usd.Stage.CreateNew(str(path.resolve()))
    stage.SetFramesPerSecond(FPS)
    stage.SetTimeCodesPerSecond(FPS)
    stage.OverridePrim("/World")
    lid = UsdGeom.Xformable(UsdGeom.Xform.Define(stage, "/World/cooker/Source/part_04"))
    lid.AddTransformOp().Set(env.lid_local * _usd_matrix(env.lid) * _usd_matrix(env.cooker).GetInverse())
    attrs = _surface_mesh(stage, "scoop_soup", LIQUIDS["scoop_soup"].color)
    pot_levels = smooth_pot_drawdown([POT_FLOOR_Z + row[1] / POT_AREA for row in records])
    ladle_surface = LadleLiquidSurface(cavity)
    for i, ((pose, _, ladle, filled, stream), phase, z) in enumerate(zip(records, phases, pot_levels)):
        pot_center = env.cooker.apply((*POT_CENTER_XY, z))
        parts = [disc(pot_center, .0915, segments=POT_SURFACE_VERTICES)]
        if filled > 1.e-10:
            height, radius = bowl.surface(filled)
            parts.append(disc((*bowl.center[:2], height), max(0., radius-.0013)))
        surface = ladle_surface.sample(pose, ladle, phase)
        if surface is not None:
            parts.append(surface)
        if stream is not None:
            parts.append(stream)
        points, faces, start = [], [], 0
        for p, f in parts:
            points.append(p)
            faces.append(f+start)
            start += len(p)
        points, faces = np.vstack(points).astype(np.float32), np.vstack(faces).astype(np.int32)
        normals = np.zeros_like(points)
        triangles = points[faces]
        face_normals = np.cross(triangles[:,1]-triangles[:,0], triangles[:,2]-triangles[:,0])
        for col in range(3):
            np.add.at(normals, faces[:,col], face_normals)
        normals /= np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1.e-10)
        for attr, value in zip(attrs, (Vt.Vec3fArray.FromNumpy(points), Vt.IntArray.FromNumpy(faces.ravel()),
                                        Vt.IntArray.FromNumpy(np.full(len(faces),3,np.int32)),
                                        Vt.Vec3fArray.FromNumpy(normals))):
            attr.Set(value, i)
            if i == 0:
                attr.Set(value)
    stage.GetRootLayer().Save()


def carry_retention_margin(records, phases, cavity):
    head = gaussian_filter1d(np.array([record[0].apply(HEAD) for record in records]), 1.3, axis=0)
    acceleration = np.gradient(np.gradient(head, 1/FPS, axis=0), 1/FPS, axis=0)
    margins = []
    for i, ((pose, _, carried, _, _), phase) in enumerate(zip(records, phases)):
        if carried > 1.e-10 and phase in {"lift", "carry", "lower_to_bowl"}:
            up = acceleration[i] + [0., 0., 9.81]
            capacity, _, _ = cavity.liquid(pose, 0., up / np.linalg.norm(up))
            margins.append(capacity - carried)
    return min(margins) if margins else 0.


def run(output, *, bowl_offset_xy=None, scoop_fraction=None, target_ml=None, seed=None):
    final_scoop_ml = None
    if seed is not None:
        dose_seed, bowl_seed = np.random.SeedSequence(seed).spawn(2)
        final_scoop_ml = float(np.random.default_rng(dose_seed).uniform(*FINAL_SCOOP_RANGE_ML))
        if bowl_offset_xy is None:
            bowl_rng = np.random.default_rng(bowl_seed)
            bowl_offset_xy = np.array([bowl_rng.uniform(*BOWL_X_RANGE_MM),
                                       bowl_rng.uniform(*BOWL_Y_RANGE_MM)]) / 1000.
    if bowl_offset_xy is None:
        bowl_offset_xy = (0., 0.)
    assets = scene_assets("scoop_soup")
    ladle_asset = assets["ladle"]
    mesh = source_mesh(ladle_asset.open(),"part_00/model")
    cavity = LadleCavity(mesh)
    env = StirWorkspace(bowl_offset_xy=bowl_offset_xy)
    bowl = Bowl(env.bowl_position)
    planner = Frames(env, center_posture=final_scoop_ml is not None)
    start = np.r_[env.cooker.position + [.016, 0., .218],180.,-55.,0.]
    test = tool_pose(start[:3])
    capacity, _, _ = cavity.liquid(test, 0.)
    safe_load = capacity * (.85 if scoop_fraction is None else scoop_fraction)
    if not cavity.voxel_volume <= safe_load <= capacity * .85:
        raise ValueError("Scoop load must range from one basin voxel to 85% of the ladle capacity.")
    target = bowl.target if scoop_fraction is None else safe_load
    if final_scoop_ml is not None:
        target = 4. * safe_load + final_scoop_ml * 1.e-6
    if target_ml is not None:
        target = target_ml * 1.e-6
    if not cavity.voxel_volume <= target <= bowl.target:
        raise ValueError(f"Serving target must range from one basin voxel to {bowl.target*1e6:.2f} mL.")
    initial = len(initial_particles(replace(LIQUIDS["scoop_soup"], spacing=STOCK_SPACING))) * STOCK_SPACING**3
    stock = initial
    carried = caught = spilled = 0.
    records, bodies, passes, contacts = [], [], [], []
    phases = ["start"]
    wall_clearance, stream_margin = np.inf, np.inf
    episode_landing_error = 0.
    vertices = mesh.convex_hull.vertices
    previous = start.copy()
    body, actual, _ = planner.add(tool_pose(previous[:3], *previous[3:]))
    bodies.append(body)
    records.append((actual, stock, carried, caught, None))
    pass_count = int(np.ceil(target / safe_load))
    while caught < target - 1.e-9 and len(passes) < pass_count:
        dose = min(safe_load, target-caught)
        stock_surface = POT_FLOOR_Z + stock/POT_AREA
        dip = tool_pose(env.cooker.position + [.020,0.,0.], yaw=200.)
        depths = np.sort(dip.apply(cavity.voxels)[:,2])
        index = min(len(depths)-1, int(np.ceil(dose/cavity.voxel_volume)))
        scoop_z = max(.090, stock_surface-depths[index]-.001)
        metered = scoop_fraction is not None or (final_scoop_ml is not None and len(passes) == 4)
        if not metered:
            scoop_z = min(scoop_z, .116)
        entry_z = max(.113, scoop_z + .003) if metered else .113
        delivered0, spilled0 = caught, spilled
        dose_ratio = dose / (capacity * .85) if metered else 1.
        start_frame = len(bodies)
        first_pour_frame = None
        landing_errors, outflow = [], []
        pour_yaw, pour_roll = (155., 84.) if final_scoop_ml is not None else (165., 90.)
        motion = segments(bowl, env.cooker, scoop_z, entry_z, dose_ratio, pour_yaw, pour_roll)
        aim = None
        if final_scoop_ml is not None:
            _, duration, position, yaw, pitch, roll = next(row for row in motion if row[0] == "pour")
            aim = aim_pour(cavity, bowl, position, dose, caught, round(duration * FPS), yaw, pitch, roll)
        for phase, duration, position, yaw, pitch, roll in motion:
            if caught >= target-1.e-9 and phase=="return":
                break
            goal = np.r_[position,yaw,pitch,roll]
            count = round(duration*FPS)
            for j in range(1,count+1):
                t = j/count
                blend = t*t*(3.-2.*t)
                row = previous + blend*(goal-previous)
                if aim is not None:
                    if phase == "carry":
                        row[:2] += blend * aim[0]
                    elif phase == "lower_to_bowl":
                        row[:2] += aim[0]
                    elif phase == "pour":
                        row[:2] += aim[j-1]
                    elif phase in {"drain", "level_over_bowl"}:
                        row[:2] += aim[-1]
                    elif phase == "return":
                        row[:2] += (1. - blend) * aim[-1]
                try:
                    body, actual, pairs = planner.add(tool_pose(row[:3],*row[3:]))
                except RuntimeError as exc:
                    raise RuntimeError(f"Scoop {len(passes)+1}, {phase}, frame {len(bodies)}: {exc}") from exc
                if pairs:
                    contacts.append([len(bodies),phase,pairs])
                near_pot = phase in {"enter","level_in_pot","scoop","lift"}
                if near_pot:
                    v = env.cooker.rotation.inv().apply(actual.apply(vertices)-env.cooker.position)
                    low = v[:,2] <= POT_RIM_Z
                    if low.any():
                        clearance = min(v[:,2].min()-.060, POT_WALL_RADIUS - np.linalg.norm(
                            v[low,:2]-POT_CENTER_XY,axis=1).max())
                        wall_clearance=min(wall_clearance,clearance)
                if phase=="scoop" and j==count:
                    wet = (actual.apply(cavity.voxels)[:,2] <= stock_surface).sum()*cavity.voxel_volume
                    if wet + 2*cavity.voxel_volume < dose:
                        raise RuntimeError(f"Immersion only supports {wet*1e6:.1f} mL of requested {dose*1e6:.1f} mL")
                    carried=dose
                    stock-=dose
                stream=None
                if carried>1.e-10:
                    retained, lip, _ = cavity.liquid(actual, 0.)
                    if phase not in {"pour","drain"} and carried > retained + 2*cavity.voxel_volume:
                        raise RuntimeError(f"Ladle retention exceeded during {phase}: {carried*1e6:.2f} > {retained*1e6:.2f} mL")
                    if phase in {"pour","drain"}:
                        volume = max(0., carried-retained)
                        if volume > 1.e-10:
                            if first_pour_frame is None:
                                first_pour_frame = len(bodies)
                            ok, margin, error, stream = stream_path(lip,actual.apply(HEAD),bowl,caught,volume*FPS)
                            landing_errors.append(error)
                            outflow.append(volume)
                            stream_margin=min(stream_margin,margin)
                            if ok:
                                caught+=volume
                            else:
                                spilled+=volume
                            carried-=volume
                bodies.append(body)
                records.append((actual,stock,carried,caught,stream))
                phases.append(phase)
            previous=goal
        max_landing_error = max(landing_errors, default=0.)
        episode_landing_error = max(episode_landing_error, max_landing_error)
        passes.append({"scoop":len(passes)+1,"loaded_ml":dose*1e6,"into_bowl_ml":(caught-delivered0)*1e6,
                       "spill_ml":(spilled-spilled0)*1e6,"spoon_residual_ml":carried*1e6,
                       "scoop_head_height_m":scoop_z, "stock_surface_height_m":stock_surface,
                       "immersed_basin_ml":wet*1e6, "start_frame":start_frame,
                       "max_stream_center_error_mm":max_landing_error*1000. if outflow else None,
                       "volume_weighted_stream_center_error_mm":float(np.average(landing_errors, weights=outflow))*1000.
                       if outflow else None,
                       "first_pour_frame":first_pour_frame, "end_frame":len(bodies)-1})
        print(passes[-1],flush=True)
        if carried>1.e-9 or spilled>spilled0:
            break
    _, brim = bowl.surface(caught)
    retention_margin = carry_retention_margin(records, phases, cavity)
    report = {
        "method":"Mass-conserving geometric liquid transfer with Newton FK and a rigid held ladle",
        "scoop_basin_capacity_ml":capacity*1e6, "bowl_brim_ml":bowl.volume[-1]*1e6,
        "bowl_serving_target_ml":target*1e6, "bowl_surface_radius_m":brim,
        "bowl_center_m":bowl.center.tolist(), "bowl_offset_xy_mm":(env.bowl_offset_xy*1000.).tolist(),
        "requested_scoop_fraction":scoop_fraction,
        "seed":seed, "sampled_final_scoop_ml":final_scoop_ml,
        "max_stream_center_error_mm":episode_landing_error*1000.,
        "stream_center_tolerance_mm":CENTER_TOLERANCE_M*1000. if final_scoop_ml is not None else None,
        "target_freeboard_mm":(bowl.rim_z-bowl.surface(target)[0])*1000,
        "passes":passes, "pinch_asset_position_m":PINCH.tolist(),
        "bowl_ml":caught*1e6,"spilled_ml":spilled*1e6,"spoon_residual_ml":carried*1e6,
        "mass_balance_error_ml":abs(initial-stock-caught-carried-spilled)*1e6,
        "pot_ml_remaining":stock*1e6,"minimum_pot_clearance_mm":wall_clearance*1000,
        "minimum_stream_rim_margin_mm":stream_margin*1000,"arm_contact_frames":len(contacts),
        "minimum_carry_retention_margin_ml":retention_margin*1e6,
        "first_contact_candidates":contacts[:1],
        "passed":bool(caught>=target-1.e-9 and spilled<=1.e-10 and carried<=1.e-10
                      and wall_clearance>0. and retention_margin>=0. and not contacts
                      and (final_scoop_ml is None or episode_landing_error <= CENTER_TOLERANCE_M)),
    }
    output.mkdir(parents=True,exist_ok=True)
    layer = output/'serving_liquid.usdc'
    write_fluid(layer,env,records,phases,bowl,cavity)
    write_replay(output/'scene.usda', env, bodies, fps=FPS, extra_layers=(layer,), bowl_position=env.bowl_position)
    (output/'report.json').write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2),flush=True)
    return report["passed"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--bowl-offset-mm", type=float, nargs=2, metavar=("DX", "DY"))
    parser.add_argument("--scoop-fraction", type=float,
                        help="Fraction of the ladle basin capacity, for one scoop unless --target-ml is given.")
    parser.add_argument("--target-ml", type=float, help="Total volume to serve in one or more scoops.")
    parser.add_argument("--five-scoop-seed", type=int,
                        help="Serve four full scoops and a random final dose, with independently sampled bowl X and Y.")
    args = parser.parse_args()
    if args.five_scoop_seed is not None and (args.scoop_fraction is not None or args.target_ml is not None):
        parser.error("--five-scoop-seed sets the scoop and target volumes.")
    if args.output is None:
        args.output = (SCENE.parent / "serve" if args.five_scoop_seed is None
                       else SCENE.parent / "serve_five_scoop" / f"seed_{args.five_scoop_seed}")
    offset = None if args.bowl_offset_mm is None else np.asarray(args.bowl_offset_mm)/1000.
    raise SystemExit(not run(args.output, bowl_offset_xy=offset, scoop_fraction=args.scoop_fraction,
                             target_ml=args.target_ml, seed=args.five_scoop_seed))
