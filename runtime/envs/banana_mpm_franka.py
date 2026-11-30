"""Pick and dock a free knife, place the serving bowl and serve four Newton MPM domains."""

from pathlib import Path

import newton
import numpy as np
import trimesh
from isaaclab.utils import configclass
from pxr import Usd, UsdGeom
from scipy.spatial.transform import Rotation

from envs._base_task import BaseTask
from envs.actor.banana_mpm import (
    FIRM_SHAPE_FREQUENCY,
    FLESH_YIELD_PRESSURE_PA,
    FLESH_YIELD_STRESS_PA,
    FLESH_YOUNG_MODULUS_PA,
    MASS,
    SPACING,
    Incision,
    resolve_piece_contact,
    Piece,
)
from envs.banana_mpm_asset import fruit_samples
from envs.banana_preparation import Task as KnifeTask
from envs.banana_cut_serve import TaskCfg as KnifeCfg, Task as ServeTask
from envs.banana_serving import ServingController, containment
from envs.banana_preparation import compose
from envs.banana_scene import load_layout, load_points
from envs.utils import Pose
from envs.utils.cartesian_servo import CartesianServo, norm_limited_vector
from envs.utils.contacts import ContactMonitor, ContactMonitorCfg

# Blade working orientation (WXYZ) from the authored pre-cut alignment.
CUT_ROTATION_WXYZ = (0.65672230, 0.72022753, -0.17031756, 0.14484492)


@configclass
class TaskCfg(KnifeCfg):
    # Cut position along the fruit and the following blade-face travel, in metres.
    cut_push_strokes: tuple = ((0.052, 0.040), (0.018, 0.025), (-0.016, 0.012))

    legacy_surface: bool = False

    def __post_init__(self):
        super().__post_init__()
        for i in range(8):
            delattr(self.scene, f"banana_piece_{i}")
        self.sim.physics.collision_decimation = 1
        self.robot.curobo_enabled = False
        # Keep the loaded shoulder response time while damping the lighter
        # wrist more strongly as tool and fruit trajectories decelerate.
        arm = self.robot.robot.actuators["panda_arm"]
        arm.stiffness = {"panda_joint[1-4]": 520., "panda_joint[5-7]": 480.}
        arm.damping = {"panda_joint[1-4]": 100., "panda_joint[5-7]": 25.}
        root = Path(__file__).resolve().parents[1]
        self.scene.light.spawn.texture_file = str(
            root / "assets/materials/banana_mpm/studio_small_03_1k.hdr"
        )
        self.scene.light.spawn.texture_format = "latlong"
        self.scene.light.spawn.visible_in_primary_ray = False
        self.scene.light.spawn.intensity = 1600.0
        self.robot.robot.spawn.usd_path = str(
            root / "assets/embodiments/franka/banana/franka_xensews_sdk.usda"
        )
        self.scene.knife.spawn.usd_path = str(root / "assets/materials/banana_mpm/knife_brushed.usda")


def blade_hull(knife):
    """Convex envelope of authored blade collision meshes in knife-body coordinates."""
    prim = knife._usd_prim()
    cache = UsdGeom.XformCache()
    inv = cache.GetLocalToWorldTransform(prim).GetInverse()
    points = []
    for child in Usd.PrimRange(prim):
        if child.GetName().startswith("Blade_") and child.IsA(UsdGeom.Mesh):
            transform = np.asarray(cache.GetLocalToWorldTransform(child) * inv).T
            p = np.asarray(UsdGeom.Mesh(child).GetPointsAttr().Get())
            points.append(p @ transform[:3, :3].T + transform[:3, 3])
    return trimesh.convex.convex_hull(np.vstack(points))


def particle_contact_surface(reference):
    """Index the convex exterior of particle centers plus their contact radii."""
    from scipy.spatial import ConvexHull

    hull_ids = ConvexHull(reference).vertices
    # Xense samples the same half-particle envelope used by _gel_contact.
    # Using only particle centers recesses both faces by up to 1.5 mm.
    offsets = trimesh.creation.icosphere(subdivisions=1, radius=SPACING / 2).vertices
    envelope = (reference[hull_ids, None, :] + offsets).reshape(-1, 3)
    hull = ConvexHull(envelope)
    surface, indices = np.unique(hull.simplices, return_inverse=True)
    parent_ids = hull_ids[surface // len(offsets)]
    local_offsets = offsets[surface % len(offsets)]
    faces = indices.reshape(-1, 3).copy()
    a, b, c = envelope[surface][faces].transpose(1, 0, 2)
    inward = (np.cross(b-a, c-a) * hull.equations[:, :3]).sum(axis=1) < 0
    faces[inward] = faces[inward, ::-1]
    return parent_ids, local_offsets, faces.astype(np.int32)


class Task(BaseTask):
    tactile_update_stride = 4
    _bilateral = KnifeTask._bilateral
    _handle_normal_forces = KnifeTask._handle_normal_forces
    pickup_knife = KnifeTask.pickup_knife
    return_knife = ServeTask.return_knife
    _move_knife_root = ServeTask._move_knife_root
    _live_tool_target_to_ee = KnifeTask._live_tool_target_to_ee
    set_tactile_targets = ServeTask.set_tactile_targets

    def _move_ee(self, target, phase):
        if phase == "bowl_above":
            # Unwind the rack-side elbow while the open hand is clear of the
            # dock. A direct Cartesian traverse can wind joint 1 to its stop.
            robot = self._robot_manager
            start = robot.get_qpos()[0, robot._arm_ids].clone()
            clearance = start.new_tensor((0., -.45, 0., -1.8, 0., 1.4, .7))
            duration = 1.875 * float((clearance - start).abs().max()) / .6
            steps = max(1, int(np.ceil(duration / self.cfg.sim.dt)))
            self.phase = "rack_to_bowl_clearance"
            for index in range(1, steps + 1):
                u = index / steps
                blend = u**3 * (10. - 15. * u + 6. * u**2)
                robot.set_arm(start + blend * (clearance - start))
                self._tick()
        self._start_servo()
        self.phase = phase
        print("BANANA_PHASE", phase, self.step_count, flush=True)
        for _ in range(round(20 / self.cfg.sim.dt)):
            hand = self._robot_manager.get_ee_pose()
            delta = target.p - hand.p
            error = Rotation.from_matrix(target.R @ hand.R.T).as_rotvec()
            if np.linalg.norm(delta) < 0.001 and np.linalg.norm(error) < 0.012:
                return True
            self.servo.command(
                np.r_[norm_limited_vector(2.6 * delta, 0.09), norm_limited_vector(2.6 * error, 0.65)]
            )
            self._tick()
        raise RuntimeError(f"{phase} tracking failed: {delta}, {error}")

    def _reset_actors(self):
        self.knife = self._actor_manager.actors["knife"]
        self.contacts = self.contacts or ContactMonitor(self, ContactMonitorCfg())
        if self._xense_manager:
            self._xense_manager.set_target_actor("knife")
        self.points = load_points(load_layout(self.cfg.layout_usd), self.cfg.task_points)
        self.mark = self.points["blade_pose_knife"]
        self._knife_vertices = np.asarray(self.knife.collision_mesh()[0])
        self._dock_pose = self.knife.get_pose()
        self._initial_knife_z = self._dock_pose.p[2]
        self._max_knife_lift = 0.0
        self._held = False
        self._tactile_names = ["knife"]
        self._sensor_meshes = {}
        self.bowl = self._actor_manager.actors["bowl"]
        board = self._actor_manager.actors["cutting_board"]
        bp = board.get_pose()
        bv = np.asarray(board.collision_mesh()[0]) @ bp.R.T + bp.p
        self.board_bounds = np.stack((bv.min(0), bv.max(0)))
        self.origin = np.array([0.43, -0.391, bv[:, 2].max()])
        from envs.actor.jam_contact_precision import configure_jam_contact_precision

        configure_jam_contact_precision()
        hull = blade_hull(self.knife)
        self.edge_vertices = np.asarray(hull.vertices)
        # Resolve the thin sheet on a 5 mm MPM grid with a half-particle
        # contact envelope on each broad face. The rendered blade is unscaled.
        envelope = trimesh.convex.convex_hull(
            np.vstack([self.edge_vertices + [0, 0, sign * SPACING / 2] for sign in (-1, 1)])
        )
        blade = newton.Mesh(envelope.vertices, envelope.faces.ravel(), compute_inertia=False)
        board_box = (self.board_bounds.mean(0) - self.origin, np.ptp(self.board_bounds, axis=0) / 2)
        if self.cfg.legacy_surface:
            from envs.actor.banana_mpm import banana
            legacy = banana()
            q = np.column_stack((0.015 - legacy[:, 1], legacy[:, 0], legacy[:, 2]))
        else:
            q = fruit_samples().copy()
        self.cut_planes = []
        self.cut_fronts = []
        self.incision = None
        self.cut_impulse_origin = np.zeros(3)
        self.uses_tacmind_surface = not self.cfg.legacy_surface
        self.rest = q.copy()
        self.pick = None
        self.pick_group = -1
        pad_size = None
        self._previous_pads = None
        if self._xense_manager:
            sensor = self._xense_manager.sensors[0]
            pad_size = (.001 * sensor.gel_w_mm, .001 * sensor.gel_h_mm)
            self._previous_pads = self._pad_poses()
        vertices, faces = self.bowl.sensor_mesh()
        shell = trimesh.Trimesh(vertices, np.asarray(faces).reshape(-1, 3), process=True)
        shell.update_faces(shell.nondegenerate_faces())
        shell.remove_unreferenced_vertices()
        shell.fix_normals()
        bowl_mesh = newton.Mesh(shell.vertices, shell.faces.ravel(), compute_inertia=False)
        self.previous_bowl = self.bowl.get_pose()
        self.pieces = [
            Piece(
                np.arange(len(q)),
                q,
                np.zeros_like(q),
                self.cfg.sim.device,
                blade,
                board_box,
                reference=q,
                pad_size=pad_size,
                bowl_mesh=bowl_mesh,
            )
        ]
        self.previous = self.knife.get_pose()
        self.phase = "rack_reset"
        self.metrics = {}
        self.last_hold = 0
        arm = self._robot_manager.robot.actuators["panda_arm"]
        self.metadata.update(
            arm_drive_stiffness_nm_per_rad=arm.stiffness[0].detach().cpu().tolist(),
            arm_drive_damping_nm_s_per_rad=arm.damping[0].detach().cpu().tolist(),
            mpm_contact_envelope_per_side_m=SPACING / 2,
            task="banana_mpm_franka",
            attachment=False,
            initialization="free knife in rack, open gripper",
            workflow_completed=[],
            transfers=[],
            flesh_elastic_stabilization="contact-projected corotational shape matching before, during, and after incision",
            flesh_material={
                "young_modulus_pa": FLESH_YOUNG_MODULUS_PA,
                "yield_stress_pa": FLESH_YIELD_STRESS_PA,
                "yield_pressure_pa": FLESH_YIELD_PRESSURE_PA,
                "shape_frequency_per_s": FIRM_SHAPE_FREQUENCY,
            },
            max_push_shape_error_m=SPACING,
            cuts=[],
            cut_push_strokes_m=self.cfg.cut_push_strokes,
            cutting_model="blade-severed cohesive links across a material plane",
            surface_source="TacMindCutting/banana",
            cut_planes=self.cut_planes,
            cut_fronts=self.cut_fronts,
            coupling="measured blade and calibrated gel poses drive one-way MPM contact",
            particle_mass_kg=MASS,
            board_bounds_m=self.board_bounds.tolist(),
        )
        self.metadata["pad_size_m"] = pad_size
        self.metadata["contact_limits"] = dict(
            max_loaded_slip_m=0.004,
            max_loaded_rotation_rad=0.15,
            max_pad_indentation_m=0.0025,
            settled_motion_m=0.002,
        )
        self._robot_manager.set_gripper(self._robot_manager.gripper_max_qpos)
        self.has_kit = any(v.cfg.visualizer_type == "kit" for v in self.sim.visualizers)
        if self.has_kit:
            self.update_fruit_surface(0)

    def update_fruit_surface(self, step, positions=None, grasp=None):
        from envs.banana_mpm_visuals import FruitSurface, TacMindSurface

        if not hasattr(self, "fruit_surface"):
            self.fruit_surface = (TacMindSurface if self.uses_tacmind_surface else FruitSurface)(self.sim.stage, self.rest)
        if positions is None:
            positions, _ = self.particle_state()
        self.surface_sample_step = step
        if self.uses_tacmind_surface:
            if grasp is None and self.pick is not None:
                pads = self._pad_poses()
                pads[:, :3] += self.origin
                grasp = self.pick_group, pads, self.pick.pad_size, self.pick.pad_depth
            self.fruit_surface.update(self, positions, grasp=grasp)
        else:
            self.fruit_surface.update(self, positions)
        self.surface_step = step

    def _update_actor_visuals(self):
        super()._update_actor_visuals()
        if getattr(self, "has_kit", False) and (self.step_count + 1) % 4 == 0:
            self.update_fruit_surface(self.step_count + 1)

    def particle_state(self):
        q = np.empty_like(self.rest)
        group = np.empty(len(q), np.int32)
        for index, p in enumerate(self.pieces):
            q[p.ids] = p.state.particle_q.numpy() + self.origin
            group[p.ids] = index
        return q, group

    def _on_step(self):
        current = self.knife.get_pose()
        start = self.previous
        pose = np.r_[start.p - self.origin, start.q[[1, 2, 3, 0]]][None].astype(np.float32)
        spin = Rotation.from_matrix(current.R @ start.R.T).as_rotvec()
        speed = (np.r_[current.p - start.p, spin] / self.cfg.sim.dt)[None].astype(np.float32)
        end = np.r_[current.p - self.origin, current.q[[1, 2, 3, 0]]][None].astype(np.float32)
        if self.phase in ("cut_1", "cut_2", "cut_3"):
            body = self.pieces[0]
            if self.incision is None:
                marker = compose(current, self.mark)
                normal = -marker.R[:, 2]
                q = body.state.particle_q.numpy()
                near = np.abs((q + self.origin - marker.p) @ normal) < 2 * SPACING
                edge = (self.edge_vertices @ current.R.T + current.p)[:, 2].min() - self.origin[2]
                if near.any() and edge <= q[near, 2].max() + SPACING / 2:
                    center = q.mean(0)
                    fit = body.material_rotation(q - center)
                    material_normal = fit @ normal
                    plane = (marker.p - self.origin - center) @ normal + body.reference.mean(
                        0
                    ) @ material_normal
                    self.cut_impulse_origin = body.blade_impulse.copy()
                    body, sliced = body.split(plane, material_normal, material_plane=True)
                    self.pieces[0] = body
                    self.pieces.append(sliced)
                    self.cut_planes.append([*material_normal.tolist(), float(plane)])
                    body.blade_side, sliced.blade_side = 1, -1
                    body.incising = True
                    self.incision = Incision(body, sliced, self.edge_vertices)
                    inc = self.incision
                    self.cut_fronts.append({
                        "pairs": np.column_stack((body.ids[inc.a], sliced.ids[inc.b])).tolist(),
                        "broken_at": [-1] * len(inc.a),
                        "max_intact_extension_m": 0.,
                    })
            cutting_parts = (body,) if self.incision is None else (self.incision.body, self.incision.sliced)
            cutting_material = self.incision is None or not self.incision.broken.all()
            before = sum((p.blade_impulse for p in cutting_parts), start=np.zeros(3))
            if self.incision is not None:
                was_broken = self.incision.broken.copy()
                self.incision.apply(end[0], speed[0], self.cfg.sim.dt)
                newly_broken = np.flatnonzero(self.incision.broken & ~was_broken)
                front = self.cut_fronts[-1]
                for link in newly_broken:
                    front["broken_at"][link] = int(self.step_count + 1)
                if len(newly_broken) and self.incision.broken.all():
                    edge = self.edge_vertices @ current.R.T + current.p
                    front["blade_clearance_at_release_m"] = float(edge[:, 2].min() - self.origin[2])
        if self._previous_pads is not None:
            pads = self._pad_poses()
            pad_speed = np.empty((2, 6))
            pad_speed[:, :3] = pads[:, :3] - self._previous_pads[:, :3]
            pad_speed[:, 3:] = (Rotation.from_quat(pads[:, 3:]) *
                                Rotation.from_quat(self._previous_pads[:, 3:]).inv()).as_rotvec()
            pose = np.vstack((pose, self._previous_pads)).astype(np.float32)
            end = np.vstack((end, pads)).astype(np.float32)
            speed = np.vstack((speed, pad_speed / self.cfg.sim.dt)).astype(np.float32)
            self._previous_pads = pads
        bowl = self.bowl.get_pose()
        prior_bowl = self.previous_bowl
        bowl_motion = (
            np.r_[prior_bowl.p - self.origin, prior_bowl.q[[1, 2, 3, 0]]],
            np.r_[bowl.p - prior_bowl.p, Rotation.from_matrix(bowl.R @ prior_bowl.R.T).as_rotvec()]
            / self.cfg.sim.dt,
        )
        self.previous_bowl = bowl
        for piece in self.pieces:
            piece.advance_on_board(
                pose,
                speed,
                end,
                self.cfg.sim.dt,
                bowl_motion,
                allow_sleep=self.incision is None and not piece.incising,
            )
        self.slice_contacts = {}
        if self.metadata.get("bowl_place_success"):
            near = [
                i
                for i, p in enumerate(self.pieces)
                if np.linalg.norm((p.state.particle_q.numpy().mean(0) + self.origin - bowl.p)[:2]) < 0.13
            ]
            for index, first in enumerate(near):
                for second in near[index + 1 :]:
                    impulse = resolve_piece_contact(self.pieces[first], self.pieces[second], self.cfg.sim.dt)
                    if impulse > 0:
                        self.slice_contacts[(first, second)] = impulse
            if near and np.linalg.norm(bowl_motion[1]) < 0.002:
                from envs.actor.banana_serving_contact import settle_bowl_contacts

                settle_bowl_contacts([self.pieces[i] for i in near], bowl_motion[0], self.cfg.sim.dt)
        if self.incision is not None:
            extension = self.incision.close_intact_links()
            front = self.cut_fronts[-1]
            front["max_intact_extension_m"] = max(extension, front["max_intact_extension_m"])
        if self.phase in ("cut_1", "cut_2", "cut_3") and cutting_material:
            impulse = sum((p.blade_impulse for p in cutting_parts), start=np.zeros(3)) - before
            self.opening_impulse_z += impulse[2]
            vz = float(speed[0, 2])
            if vz < 0:
                self.edge_work -= impulse[2] * vz
                self.compressive_impulse += max(0.0, impulse[2])

        if self.phase.startswith("push_"):
            sliced = self.pieces[-1]
            q = sliced.state.particle_q.numpy()
            residual = np.linalg.norm(q - sliced.fitted_reference(q), axis=1)
            self.peak_push_shape_error = max(self.peak_push_shape_error, float(np.quantile(residual, 0.95)))
        self.previous = current
        self.contacts._solved_step = -1
        self._max_knife_lift = max(self._max_knife_lift, current.p[2] - self._initial_knife_z)
        if self._held:
            if self._bilateral():
                self.last_hold = self.step_count
            if self.step_count - self.last_hold > 12:
                self.failures.add("knife_lost_bilateral_grasp")

    def _pad_poses(self):
        poses = self._xense_manager.gel_poses_xyzw().detach().cpu().numpy().copy()
        poses[:, :3] -= self.origin
        return poses

    @property
    def tactile_mesh_dynamic(self):
        return self.pick is not None

    def tactile_scene_mesh(self):
        if self.pick is None:
            return ServeTask.tactile_scene_mesh(self)
        q = self.pick.state.particle_q.numpy()
        center = q.mean(axis=0)
        rotation = self.pick.material_rotation(q - center)
        # Body-local vertices allow Xense to distinguish carrying the slice
        # together with the fingers from sliding it against the pads.
        transform = np.eye(4)
        transform[:3, :3] = rotation.T
        transform[:3, 3] = center + self.origin
        self._tactile_slice_pose = Pose.from_matrix(transform)
        local = (q[self._fruit_surface_ids] - center) @ rotation.T
        return local + self._fruit_surface_offsets, self._fruit_faces

    def tactile_target_pose(self, actor):
        return self._tactile_slice_pose if self.pick is not None else actor.get_pose()

    def _pinch_increment(self, gain, opening_limit, closing_limit):
        # A narrow edge can indent deeply before both pads reach the force
        # target. Leave a margin for one control tick below the 2.5 mm guard.
        load_step = gain * (self._desired_pad_load - min(self.pick.pad_loads))
        depth_step = .35 * (.0021 - max(self.pick.pad_depth))
        return np.clip(min(load_step, depth_step), opening_limit, closing_limit)

    def _tick(self):
        if self.phase in ("lift_slice", "carry_slice", "lower_slice"):
            change = self._pinch_increment(.00025, -.00005, .00012)
            self._grip_opening = np.clip(self._grip_opening - change, .001, .039)
            self._robot_manager.set_gripper(float(self._grip_opening))
        observation = self.step()
        if self._step_observer is not None:
            self._step_observer(observation)
        if self.phase in ("lift_slice", "carry_slice", "lower_slice"):
            point, rotation = self._fruit_in_hand()
            initial, basis = self._grasp_reference
            result = self.metadata["transfers"][-1]
            slip = float(np.linalg.norm(point - initial))
            angle = Rotation.from_matrix(rotation @ basis.T).magnitude()
            result["peak_slip_m"] = max(result["peak_slip_m"], slip)
            result["peak_rotation_rad"] = max(result["peak_rotation_rad"], angle)
            result["peak_pad_depth_m"] = max(result["peak_pad_depth_m"], max(self.pick.pad_depth))
            if slip > 0.004 or angle > 0.15 or result["peak_pad_depth_m"] > 0.0025:
                self.failures.add("fruit_grasp_slip_or_penetration")
        if self.failures:
            raise RuntimeError(str(self.failures))

    def _move_pads(self, target, rotation, phase):
        self.phase = phase
        print("BANANA_PHASE", phase, self.step_count, flush=True)
        stable = 0
        for _ in range(round(16 / self.cfg.sim.dt)):
            delta, error = self._drive_pads(target, rotation)
            stable = stable + 1 if np.linalg.norm(delta) < 0.001 and np.linalg.norm(error) < 0.025 else 0
            if stable >= 18:
                return
            self._tick()
        raise RuntimeError(f"{phase}: pad center error {delta}, orientation error {error}")

    def _drive_pads(self, target, rotation):
        hand = self._robot_manager.get_ee_pose()
        center = self._pad_poses()[:, :3].mean(axis=0) + self.origin
        delta = target - center
        error = Rotation.from_matrix(rotation @ hand.R.T).as_rotvec()
        omega = norm_limited_vector(1.8 * error, 0.55)
        # Slow in the last centimetres to avoid loading the board during closure.
        velocity = norm_limited_vector(1.8 * delta, 0.075) - np.cross(omega, center - hand.p)
        self.servo.command(np.r_[velocity, omega])
        return delta, error

    def _transfer_slice(self, group, offset):
        from envs.banana_grasp_geometry import plan_particle_pinch, finger_geometry_from_task
        self.pick_group = group
        self.pick = self.pieces[group]
        self._fruit_surface_ids, self._fruit_surface_offsets, self._fruit_faces = particle_contact_surface(
            self.pick.reference
        )
        self._xense_manager.set_target_actor("cutting_board")
        result = dict(group=group, bilateral=False, released=False)
        self.metadata["transfers"].append(result)
        def points():
            return self.pick.state.particle_q.numpy() + self.origin
        q = points()
        start = q.mean(axis=0)
        robot = self._robot_manager
        hand = robot.get_gripper_center_pose()
        gel_mid = self._pad_poses()[:, :3].mean(0) + self.origin
        gel_offset = hand.R.T @ (gel_mid - hand.p)
        neighbours = {
            str(i): p.state.particle_q.numpy() + self.origin for i, p in enumerate(self.pieces) if i != group
        }
        self._desired_pad_load = max(0.85, 2.5 * len(q) * MASS * 9.81 / (2 * 0.85))
        grasp, opening, sweep = plan_particle_pinch(
            q,
            neighbours,
            finger_geometry_from_task(self),
            hand.R,
            gel_offset,
            self.pick.pad_size,
            self.board_bounds[1, 2],
            SPACING,
            required_load_n=self._desired_pad_load,
        )
        vertical = grasp.R
        aim = grasp.p + vertical @ gel_offset
        result["grasp_plan"] = dict(pad_midpoint=aim.tolist(), sweep=sweep)
        # Clear the rim before moving laterally from the previous release.
        center = self._pad_poses()[:, :3].mean(0) + self.origin
        self._move_pads(np.r_[center[:2], max(0.20, center[2])], hand.R, "clear_workspace")
        robot.set_gripper(opening)
        self._move_pads(aim + [0, 0, 0.16], vertical, "above_slice")
        self._move_pads(aim, vertical, "approach_slice")
        self.phase = "grasp_slice"
        robot = self._robot_manager
        opening = robot.get_gripper_qpos()
        held = 0
        for _ in range(720):
            self._drive_pads(aim, vertical)
            change = self._pinch_increment(.00008, -.00004, .00008)
            opening = float(np.clip(opening - change, 0.001, 0.039))
            robot.set_gripper(opening)
            self._tick()
            held = held + 1 if min(self.pick.pad_loads) > .7*self._desired_pad_load else 0
            if held >= 12:
                break
        self._grip_opening = opening
        result.update(grasp_loads_n=self.pick.pad_loads.tolist(), opening_m=opening, bilateral=held>=12)
        if not result["bilateral"]:
            raise RuntimeError(f"No sustained two-pad fruit contact: {result}")
        self._grasp_reference = self._fruit_in_hand()
        result.update(peak_slip_m=0.0, peak_rotation_rad=0.0, peak_pad_depth_m=0.0)
        self._move_pads(aim + [0, 0, 0.16], vertical, "lift_slice")
        for _ in range(18):
            self._tick()
        raised = points()
        result.update(lift_m=float(raised.mean(0)[2]-start[2]),
                      board_clearance_m=float(raised[:, 2].min()-self.board_bounds[1, 2]),
                      hold_loads_n=self.pick.pad_loads.tolist())
        if result["board_clearance_m"] < 0.08 or min(self.pick.pad_loads) < 0.02:
            raise RuntimeError(f"Slice lost during lift: {result}")
        bowl = self.bowl.get_pose()
        dest = bowl.p + bowl.R @ np.r_[offset, 0.0]
        center = self._pad_poses()[:, :3].mean(0) + self.origin
        target = center.copy()
        target[:2] += dest[:2] - raised.mean(0)[:2]
        target[2] = max(0.22, center[2])
        self._move_pads(target, vertical, "carry_slice")
        target[2] = bowl.p[2] + 0.105 + (center[2] - raised[:, 2].min())
        self._move_pads(target, vertical, "lower_slice")
        self.phase = "release_slice"
        for gap in np.linspace(robot.get_gripper_qpos(), .039, 90):
            robot.set_gripper(float(gap))
            self._tick()
        self._move_pads(target + [0, 0, 0.10], vertical, "withdraw_fingers")
        self.phase = "placed_settle"
        # The last slice can rock on earlier pieces. Wait for the same
        # one-second drift and support check after the hand clears the rim.
        for window in range(30):
            centers, support, indirect = [], [], []
            for _ in range(round(1.0 / self.cfg.sim.dt)):
                self._tick()
                centers.append(points().mean(0))
                support.append(self.pick.bowl_normal_impulse)
                indirect.append(
                    sum(impulse for pair, impulse in self.slice_contacts.items() if group in pair)
                )
            drift = float(np.linalg.norm(np.ptp(centers, axis=0)))
            if drift < 0.002 and sum(support) + sum(indirect) > 0:
                break
        q = points()
        check = containment(q, self.bowl.get_pose())
        result.update(
            containment=check,
            settled_motion_m=drift,
            settle_windows=window + 1,
            bowl_impulse_ns=float(sum(support)),
            neighbour_impulse_ns=float(sum(indirect)),
            release_loads_n=self.pick.pad_loads.tolist(),
            released=bool(robot.get_gripper_qpos() > 0.033 and max(self.pick.pad_loads) < 0.01),
        )
        return bool(
            result["released"]
            and check["inside"]
            and result["settled_motion_m"] < 0.002
            and sum(support) + sum(indirect) > 0
        )

    def _fruit_in_hand(self):
        hand = self._robot_manager.get_ee_pose()
        q = self.pick.state.particle_q.numpy().astype(float)
        center = q.mean(0)
        return (
            (center + self.origin - hand.p) @ hand.R,
            hand.R.T @ self.pick.material_rotation(q - center).T,
        )

    def _move_edge(self, target, phase):
        self.phase = phase
        print("BANANA_PHASE", phase, self.step_count, flush=True)
        # Close the loop at the physical blade, including small in-hand motion.
        for _ in range(round(8 / self.cfg.sim.dt)):
            knife = self.knife.get_pose()
            blade = compose(knife, self.mark)
            delta = target - blade.p
            angular = Rotation.from_matrix(self.orientation @ knife.R.T).as_rotvec()
            if np.linalg.norm(delta) < 0.0009 and np.linalg.norm(angular) < 0.025:
                return
            omega = norm_limited_vector(3 * angular, 0.35)
            lever = blade.p - self._robot_manager.get_ee_pose().p
            linear = norm_limited_vector(3 * delta, 0.095) - np.cross(omega, lever)
            self.servo.command(np.r_[linear, omega])
            observation = self.step()
            if self._step_observer is not None:
                self._step_observer(observation)
            if self.failures:
                raise RuntimeError(str(self.failures))
        raise RuntimeError(f"{phase} tracking error {delta.tolist()}, angle {angular.tolist()}")

    def _remnant_cut_target(self, y):
        remnant = self.pieces[0]
        q = remnant.state.particle_q.numpy()
        # Identify the desired section by its rest coordinates; the positions
        # used for targeting come from the current simulation.
        distance = np.abs(remnant.reference[:, 1] - y)
        band = distance <= distance.min() + SPACING
        center = self.origin + np.median(q[band], axis=0)
        knife = self.knife.get_pose()
        blade = compose(knife, self.mark)
        vertices = self.edge_vertices @ knife.R.T + knife.p
        low = vertices[vertices[:, 2] <= vertices[:, 2].min() + SPACING / 4]
        # The near-flat cutting edge spans several centimetres. Put its
        # midpoint above the target so the curved tip does not mash the lip.
        edge_mid_x = (low[:, 0].min() + low[:, 0].max()) / 2
        return center[:2] + [blade.p[0] - edge_mid_x, 0.]

    def _start_servo(self):
        self.servo = CartesianServo(
            self._robot_manager,
            self.cfg.sim.dt,
            velocity_limit=0.9,
            acceleration_limit=4.0,
            jerk_limit=45.0,
        )

    def _play_once(self):
        if not self.pickup_knife():
            return False
        self.metadata["workflow_completed"].append("pickup_knife")
        self._start_servo()
        self.orientation = Rotation.from_quat(np.asarray(CUT_ROTATION_WXYZ)[[1, 2, 3, 0]]).as_matrix()
        staging = compose(self.knife.get_pose(), self.mark).p.copy()
        staging[2] += 0.12
        self._move_edge(staging, "orient_knife_above_rack")
        self.delay(16)
        for i, (y, travel) in enumerate(self.cfg.cut_push_strokes, 1):
            target = self.origin + [0.0, y, 0.064]
            if i > 1:
                target[:2] = self._remnant_cut_target(y)
            self._move_edge(target, f"align_{i}")
            if i > 1:
                # Check again after the traverse, since the free fruit may
                # still be settling when the arm starts moving.
                latest = self._remnant_cut_target(y)
                if np.linalg.norm(latest - target[:2]) > 0.005:
                    target[:2] = latest
                    self._move_edge(target, f"align_{i}")
            blade = compose(self.knife.get_pose(), self.mark)
            vertices = self.edge_vertices @ self.knife.get_pose().R.T + self.knife.get_pose().p
            target[2] = self.origin[2] + 0.0008 + blade.p[2] - vertices[:, 2].min()
            remain = self.pieces[0]
            impulse0 = remain.blade_impulse.copy()
            self.opening_impulse_z = self.edge_work = self.compressive_impulse = 0.
            self._move_edge(target, f"cut_{i}")
            if self.incision is None:
                raise RuntimeError("Knife missed the material plane")
            draws = []
            for _ in range(3):
                if self.incision.broken.all():
                    break
                knife = self.knife.get_pose()
                pose = np.r_[knife.p - self.origin, knife.q[[1, 2, 3, 0]]]
                draw = self.incision.finishing_draw(pose)
                if np.linalg.norm(draw) < 0.001:
                    break
                target[:2] += draw[:2]
                draws.append(draw.tolist())
                self._move_edge(target, f"cut_{i}")
            knife = self.knife.get_pose()
            blade = compose(knife, self.mark)
            height = (self.edge_vertices @ knife.R.T + knife.p)[:, 2].min() - self.origin[2]
            body, sliced = self.incision.body, self.incision.sliced
            reaction = float((self.cut_impulse_origin - impulse0 + body.blade_impulse + sliced.blade_impulse)[2])
            broken = int(self.incision.broken.sum())
            total = len(self.incision.broken)
            if broken != total:
                raise RuntimeError(f"Incomplete incision {i}: severed {broken}/{total} links")
            fracture_work = self.incision.fracture_work
            fracture_impulse_z = float(self.incision.fracture_impulse[2])
            self.incision = None
            # The larger cut piece also has an exposed face. Continue the
            # same strain/contact update after withdrawing the blade.
            body.detached_slice = True
            body.incising = False
            normal = -blade.R[:, 2]
            if not (
                -0.0005 < height < 0.003 and self.opening_impulse_z > 0 and self.edge_work > 0 and self.compressive_impulse > 0 and normal[1] > 0.98 and self._bilateral()
            ):
                raise RuntimeError(
                    f"Incomplete cut {i}: height {height}, opening impulse {self.opening_impulse_z}, full impulse {reaction}, work {self.edge_work}, normal {normal}"
                )
            # Hold the blade at depth briefly while the freshly released faces
            # unload. Measure the ensuing transverse push from that settled cut.
            self.phase = f"settle_cut_{i}"
            self.delay(round(0.15 / self.cfg.sim.dt))
            initial = sliced.state.particle_q.numpy().mean(0)
            rest0 = body.state.particle_q.numpy().mean(0)
            self.peak_push_shape_error = 0.0
            # Clear the board and the stationary cut lip before sweeping the
            # exposed slice with the blade face. Both motions use joint drives.
            clearance = min(0.006, travel / 4)
            target[1] += clearance
            target[2] += 0.008
            self._move_edge(target, f"clear_lip_{i}")
            target[1] += travel - clearance
            self._move_edge(target, f"push_{i}")
            target[2] = self.origin[2] + 0.064
            body.blade_side = sliced.blade_side = 0
            self._move_edge(target, f"lift_{i}")
            self.delay(12)
            q = sliced.state.particle_q.numpy()
            rest = body.state.particle_q.numpy()
            moved = float(q.mean(0)[1] - initial[1])
            drift = float(rest.mean(0)[1] - rest0[1])
            gap = float(q[:, 1].min() - rest[:, 1].max())
            self.metadata["cuts"].append(
                {
                    "stroke": i,
                    "finishing_draws_m": draws,
                    "severed_links": broken,
                    "initial_links": total,
                    "fracture_work_J": fracture_work,
                    "fracture_reaction_z_Ns": fracture_impulse_z,
                    "clearance_m": float(height),
                    "push_m": moved,
                    "commanded_push_m": travel,
                    "remainder_dy_m": drift,
                    "gap_m": gap,
                    "peak_push_shape_p95_m": self.peak_push_shape_error,
                    "blade_reaction_z_Ns": reaction,
                    "active_incision_net_impulse_z_Ns": self.opening_impulse_z,
                    "downstroke_net_work_J": self.edge_work,
                    "downstroke_compressive_impulse_Ns": self.compressive_impulse,
                }
            )
            if self.peak_push_shape_error > SPACING:
                self.failures.add(f"slice_{i}_shape_lost")
                return False
            if not (moved > 0.6 * travel and abs(drift) < 0.25 * travel and gap > 2 * SPACING):
                self.failures.add(f"push_{i}_failed")
                return False
        self.metadata["workflow_completed"].append("cut_banana")
        if not self.return_knife():
            return False
        self.metadata["workflow_completed"].append("return_knife")
        serving = ServingController(self, fruit_actors=())
        if not serving.place_bowl():
            return False
        self.metadata["workflow_completed"].append("place_bowl")
        self._start_servo()
        for group, offset in (
            (1, (-0.033, 0.025)),
            (2, (0.033, 0.025)),
            (3, (0.027, -0.030)),
            (0, (-0.023, -0.021)),
        ):
            if not self._transfer_slice(group, offset):
                return False
        self.phase = "verify_bowl"
        first = [p.state.particle_q.numpy().mean(0) for p in self.pieces]
        grounded = np.zeros(len(first), dtype=int)
        for _ in range(round(1.0 / self.cfg.sim.dt)):
            self._tick()
            supported = {i for i, p in enumerate(self.pieces) if p.bowl_normal_impulse > 0}
            for _ in self.pieces:
                for pair in self.slice_contacts:
                    if supported.intersection(pair):
                        supported.update(pair)
            for i in supported:
                grounded[i] += 1
        drift = [
            float(np.linalg.norm(p.state.particle_q.numpy().mean(0) - point))
            for p, point in zip(self.pieces, first)
        ]
        self.metadata["bowl_settle"] = dict(drift_m=drift, supported_steps=grounded.tolist())
        if max(drift) > 0.002 or np.any(grounded < round(1.0 / self.cfg.sim.dt)):
            self.failures.add("unstable_or_unsupported_bowl_contents")
            return False
        self.metadata["workflow_completed"].append("serve_bananas")
        return True

    def final_check(self, observation=None):
        bowl = self.bowl.get_pose()
        destinations = [containment(p.state.particle_q.numpy() + self.origin, bowl) for p in self.pieces]
        self.metadata["final_bowl_containment"] = destinations
        return (
            self.metadata["workflow_completed"]
            == ["pickup_knife", "cut_banana", "return_knife", "place_bowl", "serve_bananas"]
            and len(destinations) == 4
            and all(row["inside"] and row["minimum_local_z_m"] < 0.08 for row in destinations)
            and not self.failures
        )
