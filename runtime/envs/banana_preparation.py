"""Annotated physical knife pickup and contact-triggered banana seam cutting."""

from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from isaaclab.assets import AssetBaseCfg
from isaaclab.sim import GroundPlaneCfg
from isaaclab.utils import configclass
from isaaclab_newton.physics import NewtonCfg, MJWarpSolverCfg
from isaaclab.sim import SimulationCfg

from ._base_task import BaseTask, BaseTaskCfg, BaseSceneCfg
from .banana_scene import LAYOUT, POINTS, load_layout, load_points, configure_scene
from .banana_cutting import BananaSeams
from .actor.physics import ActorPhysicsCfg, ContactMaterialCfg
from .environment import environment_preset, TabletopCfg
from .utils import Pose
from .utils.contacts import ContactMonitor, ContactMonitorCfg


def compose(a, b):
    return Pose.from_matrix(a.to_transformation_matrix() @ b.to_transformation_matrix())


@configclass
class SceneCfg(BaseSceneCfg):
    # Preserve the original Isaac Lab ground collider for the knife workflow.
    ground = AssetBaseCfg(
        prim_path="/World/defaultGroundPlane", spawn=GroundPlaneCfg(color=(0.28, 0.29, 0.30))
    )


@configclass
class TaskCfg(BaseTaskCfg):
    scene: SceneCfg = SceneCfg(num_envs=1, env_spacing=2, replicate_physics=True)
    sim: SimulationCfg = SimulationCfg(dt=1 / 120, device="cuda:0",
        physics=NewtonCfg(solver_cfg=MJWarpSolverCfg(integrator="implicitfast"), num_substeps=8))
    environment: TabletopCfg = environment_preset("kitchen_refined")
    layout_usd: str | None = None
    task_points: str | None = None
    include_other_props: bool = True
    record_diagnostics: bool = True
    minimum_pickup_height_m: float = 0.04
    maximum_grasp_slip_m: float = 0.035
    maximum_grasp_rotation_slip_rad: float = 0.2
    maximum_grasp_contact_loss_s: float = 0.15
    grasp_normal_force_n: float = 15.0
    gripper_drive_force_limit_n: float = 40.0
    cut_speed_m_s: float = 0.015
    cut_board_clearance_m: float = 0.002
    cut_board_penetration_tolerance_m: float = 0.0005
    cut_completion_tolerance_m: float = 0.003
    # Keep uncut rigid surfaces together under gravity/contact. These are
    # numerical weld parameters, not measured fruit material properties.
    seam_solref: tuple = (0.004, 1.0)
    seam_solimp: tuple = (0.999, 0.9999, 0.001, 0.5, 2.0)

    def __post_init__(self):
        super().__post_init__()
        if self.scene.num_envs != 1:
            raise ValueError("banana_preparation currently requires num_envs=1")
        layout = load_layout(self.layout_usd)
        points = load_points(layout, self.task_points)
        configure_scene(self.scene, layout, points=points, include_other_props=self.include_other_props)
        if not isinstance(self.sim.physics, NewtonCfg):
            raise ValueError("Banana weld release requires Newton/MuJoCo")
        solver = self.sim.physics.solver_cfg
        solver.integrator = "implicitfast"
        # Preserve compliant normal contact while making the friction
        # constraints resist slow tangential/torsional creep during holding.
        solver.cone = "elliptic"
        solver.impratio = 100.0
        solver.iterations = 100
        solver.use_mujoco_contacts = False
        solver.nconmax = 2048
        solver.njmax = 8192
        self.sim.physics.num_substeps = max(8, self.sim.physics.num_substeps)
        self.sim.physics.default_shape_cfg.gap = 0.0001
        # A finite finger pad supports frictional spin resistance. The
        # 5 mm torsional coefficient is an uncalibrated effective patch radius;
        # no rolling constraint, attachment, or knife pose correction is added.
        self.actor_physics = dict(self.actor_physics)
        for key, pattern in (
            ("knife_handle_contact", "*/knife/RealCollision/Handle_*"),
            ("finger_pad_contact", "*/panda_*finger/XenseWS/Collision/finger/mesh"),
        ):
            self.actor_physics[key] = ActorPhysicsCfg(path=pattern,
                material=ContactMaterialCfg(contact_dimension=4, torsional_friction_radius_m=.005))
        self.robot.actual_ik_calibration = False
        # A single mimic leader supplies both pad loads. This task uses a
        # 40 N total drive budget, then verifies 15 N on each actual contact.
        self.robot.robot.actuators["panda_hand"].joint_effort_limit = self.gripper_drive_force_limit_n
        # Retain shoulder damping; the light wrist should not be limited to
        # 12/80 = .15 rad/s by its own viscous drive while tracking a plan.
        self.robot.robot.actuators["panda_arm"].damping = {
            "panda_joint[1-4]": 80.0, "panda_joint[5-7]": 15.0}



class Task(BaseTask):
    def __init__(self, cfg, **kwargs):
        self.layout = load_layout(cfg.layout_usd)
        self.points = load_points(self.layout, cfg.task_points)
        self.seams = BananaSeams(self.layout["seams"], solref=cfg.seam_solref, solimp=cfg.seam_solimp)
        cfg.newton_builder_hook = self.seams.builder_hook
        super().__init__(cfg, **kwargs)
        if self.contacts is None:
            self.contacts = ContactMonitor(self, ContactMonitorCfg())

    def _reset_actors(self):
        self.knife = self._actor_manager.actors["knife"]
        self.pieces = [self._actor_manager.actors[f"banana_piece_{i}"] for i in range(8)]
        self.seams.reset()
        self.phase = "reset"
        self._held = False
        self._initial_knife_z = float(self.knife.get_pose().p[2])
        self._max_knife_lift = 0.0
        self._knife_to_ee = None
        self._last_bilateral_step = -10000
        self._planning_exclude_actors = {"knife"}
        self._cut_frames = {}
        reference = self.layout["seams"][self.points["seam_index"]]
        offset = self.points["cut_pose_world"].p - np.asarray(reference["anchor_world_m"])
        for index in self.points.get("cut_seam_indices", [self.points["seam_index"]]):
            seam = self.layout["seams"][index]
            body = self.pieces[index].get_pose()
            marker = Pose(np.asarray(seam["anchor_world_m"]) + offset, self.points["cut_pose_world"].q)
            self._cut_frames[index] = (
                compose(body.inv(), self.layout["banana_pose"]), compose(body.inv(), marker),
                body.R.T @ (np.asarray(seam["anchor_world_m"]) - body.p),
                body.R.T @ np.asarray(seam["normal_world"]))
        self._cut_index = self.points["seam_index"]
        # Store the marker in the seam's first body's local frame so it follows
        # real fruit motion, including edits to its initial orientation.
        anchor_body = self.pieces[self._cut_index].get_pose()
        self._banana_in_piece = compose(anchor_body.inv(), self.layout["banana_pose"])
        self._cut_in_piece = compose(anchor_body.inv(), self.points["cut_pose_world"])
        seam = self.layout["seams"][self._cut_index]
        self._seam_anchor_in_piece = anchor_body.R.T @ (np.asarray(seam["anchor_world_m"]) - anchor_body.p)
        self._seam_normal_in_piece = anchor_body.R.T @ np.asarray(seam["normal_world"])
        marker = self.points["cut_pose_world"]
        seam_offset = abs(float(np.dot(marker.p - seam["anchor_world_m"], seam["normal_world"])))
        if seam_offset > 0.004 or abs(float(np.dot(marker.R[:, 2], seam["normal_world"]))) < 0.97:
            raise ValueError("CutFrame must align with the selected seam; move it or change seam_index")
        self._previous_blade = compose(self.knife.get_pose(), self.points["blade_pose_knife"])
        self._knife_vertices = np.asarray(self.knife.collision_mesh()[0], dtype=float)
        self._cutting_board = self._actor_manager.actors["cutting_board"]
        board_vertices = np.asarray(self._cutting_board.collision_mesh()[0], dtype=float)
        self._board_top_local_m = float(board_vertices[:, 2].max())
        self._cut_complete = False
        self.metadata.update(task="banana_preparation", attachment=False,
            cutting_model=("contact_and_depth_gated_presegmented_rigid_welds"
                if self.points.get("release_after_full_depth", False)
                else "contact_triggered_release_of_presegmented_rigid_welds"),
            layout_usd=self.layout["scene_usd"], task_points=self.cfg.task_points,
            selected_seam=self._cut_index, pickup_success=False, cut_started=False,
            grasp_target_normal_force_n=self.cfg.grasp_normal_force_n,
            gripper_total_drive_limit_n=self.cfg.gripper_drive_force_limit_n,
            seam_solref=self.cfg.seam_solref, seam_solimp=self.cfg.seam_solimp,
            cut_success=False, cut_stroke_complete=False,
            released_seams=[], cut_events=[])
        self.metadata.update(requested_cuts=self.points.get("cut_seam_indices", [self._cut_index]),
            completed_cuts=[], cut_strokes=[], cut_speed_multiplier=self.points.get("cut_speed_multiplier", 1.0))
        from isaaclab_newton.physics import NewtonManager
        model = NewtonManager.get_model()
        condim = model.mujoco.condim.numpy()
        torsion = model.shape_material_mu_torsional.numpy()
        patch = [dict(label=label, dimension=int(condim[i]), torsional_radius_m=float(torsion[i]))
                 for i, label in enumerate(model.shape_label)
                 if "/knife/RealCollision/Handle_" in label
                 or ("/XenseWS/Collision/finger/mesh" in label)]
        if any(row["dimension"] != 4 for row in patch):
            raise RuntimeError("Finite contact patch configuration did not reach the solver")
        self.metadata["contact_patch_parameters"] = patch
        solver = NewtonManager._solver
        self.metadata["solver_contact_options"] = dict(
            cone=int(solver.mj_model.opt.cone), impratio=float(solver.mj_model.opt.impratio),
            iterations=int(solver.mj_model.opt.iterations))
        mapping = solver.mjc_geom_to_newton_shape.numpy()[0]
        self.metadata["compiled_contact_patches"] = [
            dict(label=model.shape_label[int(shape)], dimension=int(solver.mj_model.geom_condim[g]),
                 friction=solver.mj_model.geom_friction[g].tolist())
            for g, shape in enumerate(mapping) if shape >= 0 and
            ("/knife/RealCollision/Handle_" in model.shape_label[int(shape)]
             or "/XenseWS/Collision/finger/mesh" in model.shape_label[int(shape)])]
        for index, label in enumerate(model.body_label):
            if label.rstrip("/").endswith("/knife"):
                self.metadata["knife_mass_properties"] = dict(
                    body_label=label, mass_kg=float(model.body_mass.numpy()[index]),
                    com_local_m=model.body_com.numpy()[index].tolist())
        self.metrics = dict(knife_lift_m=0.0, released_seams=[], grasp_slip_m=0.0)
        if self._xense_manager is not None:
            self._xense_manager.set_target_actor("knife")

    def _bilateral(self, pairs=None):
        pairs = self.contacts.pairs() if pairs is None else pairs
        return all(any(any("knife" in path.split("/") for path in pair)
            and any(side in path and "/XenseWS/Collision/" in path for path in pair) for pair in pairs)
            for side in ("panda_leftfinger", "panda_rightfinger"))

    def _handle_normal_forces(self):
        """Solved compressive normal loads on the two pads, in newtons."""
        from isaaclab_newton.physics import NewtonManager
        self.contacts.pairs()
        c = self.contacts._force_contacts
        n = int(c.rigid_contact_count.numpy()[0])
        force = c.force.numpy()[:n, :3]
        normal = c.rigid_contact_normal.numpy()[:n]
        shape0 = c.rigid_contact_shape0.numpy()[:n]
        shape1 = c.rigid_contact_shape1.numpy()[:n]
        labels = NewtonManager.get_model().shape_label
        result = {"left": 0.0, "right": 0.0}
        for i, (a, b) in enumerate(zip(shape0, shape1)):
            if a < 0 or b < 0:
                continue
            pair = (labels[a], labels[b])
            if not any("/knife/RealCollision/Handle_" in name or name.endswith("/knife/Collision") for name in pair):
                continue
            load = max(0.0, -float(np.dot(force[i], normal[i])))
            for side in result:
                if any(f"panda_{side}finger" in name and "/XenseWS/Collision/" in name for name in pair):
                    result[side] += load
        return result

    def _on_step(self):
        if not hasattr(self, "knife"):
            return
        pose = self.knife.get_pose()
        self._max_knife_lift = max(self._max_knife_lift, float(pose.p[2] - self._initial_knife_z))
        self.metrics["knife_lift_m"] = self._max_knife_lift
        if self._held:
            # The episode observer may have cached contacts at this counter
            # before the new physics tick; refresh for current-step checks.
            self.contacts._solved_step = -1
            pairs = self.contacts.pairs()
            if getattr(self.cfg, "record_diagnostics", False) and self.step_count % 12 == 0:
                from isaaclab_newton.physics import NewtonManager
                model = NewtonManager.get_model()
                c = self.contacts._force_contacts
                count = int(c.rigid_contact_count.numpy()[0])
                force = c.force.numpy()[:count]
                a = c.rigid_contact_shape0.numpy()[:count]
                b = c.rigid_contact_shape1.numpy()[:count]
                normal = c.rigid_contact_normal.numpy()[:count]
                rows = []
                for i, (sa, sb) in enumerate(zip(a, b)):
                    if sa < 0 or sb < 0:
                        continue
                    labels = [model.shape_label[sa], model.shape_label[sb]]
                    if any("/knife/" in name for name in labels) and np.linalg.norm(force[i, :3]) > .001:
                        rows.append(dict(shapes=labels, force_on_shape0=force[i].tolist(),
                                         normal_0_to_1=normal[i].tolist()))
                self.metadata.setdefault("held_contact_trace", []).append(
                    dict(step=self.step_count, phase=self.phase, contacts=rows))
            if self._bilateral(pairs):
                self._last_bilateral_step = self.step_count
            relative = compose(pose.inv(), self._robot_manager.get_ee_pose())
            self.metrics["grasp_slip_m"] = float(np.linalg.norm(relative.p - self._knife_to_ee.p))
            self.metrics["grasp_rotation_slip_rad"] = float(Rotation.from_matrix(
                relative.R @ self._knife_to_ee.R.T).magnitude())
            self.metrics["bilateral_contact_age_steps"] = self.step_count - self._last_bilateral_step
            if self.phase in {"cutting", "cut_hold"}:
                clearance = self._knife_board_clearance(pose)
                self.metrics["blade_board_clearance_m"] = clearance
                previous = self.metrics.get("minimum_blade_board_clearance_m", clearance)
                self.metrics["minimum_blade_board_clearance_m"] = min(previous, clearance)
                if clearance < -self.cfg.cut_board_penetration_tolerance_m:
                    self.failures.add("knife_board_penetration")
            if self.phase == "cutting" and self._cut_index not in self.seams.released_indices:
                self._try_cut(pairs)
        self._previous_blade = compose(pose, self.points["blade_pose_knife"])

    def _try_cut(self, pairs):
        blade = compose(self.knife.get_pose(), self.points["blade_pose_knife"])
        target = compose(self.pieces[self._cut_index].get_pose(), self._cut_in_piece)
        piece = self.pieces[self._cut_index].get_pose()
        seam_anchor = piece.p + piece.R @ self._seam_anchor_in_piece
        seam_normal = piece.R @ self._seam_normal_in_piece
        delta = blade.p - self._previous_blade.p
        # Blade Z is the cut-plane normal; blade X is the finite cutting edge.
        normal_error = abs(float(np.dot(blade.p - seam_anchor, seam_normal)))
        alignment = abs(float(np.dot(blade.R[:, 2], seam_normal)))
        along_edge = abs(float(np.dot(blade.p - target.p, target.R[:, 0])))
        above = float(np.dot(blade.p - target.p, target.R[:, 1]))
        descending = float(np.dot(delta, target.R[:, 1])) < -1e-7
        touched = [pair for pair in pairs if any("knife" in s.split("/") and "Collision" in s for s in pair)
            and any(f"banana_piece_{j}" in s for j in (self._cut_index, self._cut_index + 1) for s in pair)]
        held = self.step_count - self._last_bilateral_step <= self._contact_grace_steps()
        if self.points.get("release_after_full_depth", False):
            valid = (held and alignment > .97 and not self.failures
                and normal_error < .004 and along_edge < .06)
            if touched and descending and valid and above < .025 and self._pending_cut_contact is None:
                self._pending_cut_contact = dict(step=self.step_count, seam=self._cut_index,
                    blade_pose_wxyz=blade.tolist(), solved_contact_pairs=touched,
                    board_clearance_m=self._knife_board_clearance())
                self.metadata.setdefault("cut_contacts", []).append(self._pending_cut_contact)
            if self._pending_cut_contact is None or not valid or not descending:
                return
            remaining = float(np.dot(blade.p - self._active_cut_end.p, self._active_cut_up))
            clearance = self._knife_board_clearance()
            if not (-.002 <= remaining <= .0025 and -.0005 <= clearance <= .005):
                return
            if self.seams.release(self._cut_index):
                self.metadata["cut_started"] = True
                self.metadata["cut_events"].append(dict(step=self.step_count, seam=self._cut_index,
                    contact_step=self._pending_cut_contact["step"], remaining_depth_m=remaining,
                    board_clearance_m=clearance, blade_pose_wxyz=blade.tolist(),
                    solved_contact_pairs=self._pending_cut_contact["solved_contact_pairs"],
                    normal_error_m=normal_error, bilateral_contact_age_steps=self.step_count-self._last_bilateral_step))
                self.metadata["released_seams"] = list(self.seams.released_indices)
                self.metrics["released_seams"] = list(self.seams.released_indices)
            return
        if (touched and held and descending and alignment > 0.97
                and not self.failures and normal_error < 0.004
                and along_edge < 0.06 and above < 0.025):
            if self.seams.release(self._cut_index):
                self.metadata["cut_started"] = True
                event = dict(step=self.step_count, seam=self._cut_index,
                    blade_pose_wxyz=blade.tolist(), seam_pose_wxyz=target.tolist(),
                    normal_error_m=normal_error, above_center_m=above,
                    solved_contact_pairs=touched, bilateral_contact_age_steps=self.step_count-self._last_bilateral_step)
                self.metadata["cut_events"].append(event)
                self.metadata["released_seams"] = list(self.seams.released_indices)
                self.metrics["released_seams"] = list(self.seams.released_indices)

    def _move_ee(self, pose, phase):
        self.phase = phase
        if phase in {"cutting", "cut_retract", "cut_align", "kerf_entry"}:
            from .utils.skill import follow
            current = self._robot_manager.get_ee_pose()
            speed_scale = self.points.get("cut_speed_multiplier", 1.0)
            speed = self.cfg.cut_speed_m_s * speed_scale
            duration = max(self.cfg.sim.dt, float(np.linalg.norm(pose.p - current.p)) / speed)
            interrupt_at_touch = (phase == "cutting" and self.points.get("enter_kerf_after_release", False)
                and not self.points.get("release_after_full_depth", False)
                and self._cut_index not in self.seams.released_indices)
            contact_released = lambda observation: self._cut_index in self.seams.released_indices
            def waypoint_or_contact(observation):
                actual = self._robot_manager.get_ee_pose()
                return (contact_released(observation) or (
                    np.linalg.norm(actual.p - pose.p) < .0008
                    and Rotation.from_matrix(pose.R @ actual.R.T).magnitude() < .03))
            if not self.move(follow(self, pose, duration=duration, timeout=3.,
                    linear_limit=speed, angular_limit=.04,
                    velocity_limit=.15 * speed_scale, position_gain=2 * speed_scale,
                    acceleration_limit=.5 * speed_scale**2, jerk_limit=5 * speed_scale**3,
                    position_tolerance=.0008,
                    until=waypoint_or_contact if interrupt_at_touch else None,
                    phase=phase), tag=phase):
                self.failures.add("cutting_tracking_failed")
                return False
            if interrupt_at_touch and contact_released(None):
                return True
        # Tactile sensing is observational here; preserve the planned-motion
        # arrival controller whether or not Xense is enabled.
        elif not self.move(self.atom.move_to_pose(pose, settle=True, settle_with_contact_frame=False), tag=phase,
                time_dilation_factor=self.points.get("transport_time_scale", .4)):
            return False
        for _ in range(360):
            self.delay(1)
            actual = self._robot_manager.get_ee_pose()
            if np.linalg.norm(actual.p - pose.p) < 0.004:
                break
        actual = self._robot_manager.get_ee_pose()
        error = float(np.linalg.norm(actual.p - pose.p))
        angle = float(Rotation.from_matrix(pose.R @ actual.R.T).magnitude())
        self.metadata.setdefault("tracking", []).append(dict(phase=phase, error_m=error,
            rotation_error_rad=angle, target=pose.tolist(), actual=actual.tolist(),
            measured_q=self._robot_manager.get_qpos()[0].cpu().tolist(),
            target_q=self._robot_manager.robot.data.joint_pos_target.torch[0].cpu().tolist()))
        if error > 0.008 or angle > 0.05:
            self.failures.add(phase + "_tracking_error")
            return False
        return True

    def _tool_target_to_ee(self, blade_target):
        knife_target = compose(blade_target, self.points["blade_pose_knife"].inv())
        return compose(knife_target, self._knife_to_ee)

    def _live_tool_target_to_ee(self, blade_target):
        relation = compose(self.knife.get_pose().inv(), self._robot_manager.get_ee_pose())
        return compose(compose(blade_target, self.points["blade_pose_knife"].inv()), relation)

    def _continuous_cut(self, cut, end):
        """Touch the rim, enter the existing kerf while welded, then cut through."""
        from .utils.skill import follow
        self.phase = "cutting"
        self._active_cut_end = end
        self._active_cut_up = cut.R[:, 1]

        def descend(target, stop_on_contact):
            start = compose(self.knife.get_pose(), self.points["blade_pose_knife"])
            distance = float(np.linalg.norm(target.p - start.p))
            duration = max(.1, 1.5 * distance / self.points.get("stroke_speed_m_s", .022))
            def trajectory(observation, elapsed):
                fraction = min(elapsed / duration, 1.)
                blend = fraction * fraction * (3 - 2 * fraction)
                pose = Pose(start.p + (target.p - start.p) * blend, target.q)
                return self._live_tool_target_to_ee(pose)
            def finished(observation):
                if stop_on_contact:
                    return self._pending_cut_contact is not None
                actual = compose(self.knife.get_pose(), self.points["blade_pose_knife"])
                return (np.linalg.norm(actual.p-target.p) < .001
                    and Rotation.from_matrix(target.R @ actual.R.T).magnitude() < .005)
            return self.move(follow(self, trajectory, duration=duration, timeout=3., until=finished,
                linear_limit=.04, angular_limit=.08, velocity_limit=.45,
                position_gain=8., acceleration_limit=2., jerk_limit=20., phase="cutting"), tag="cutting")

        if not descend(end, True):
            self.failures.add("cut_surface_contact_missing")
            return None
        piece = self.pieces[self._cut_index].get_pose()
        normal = piece.R @ self._seam_normal_in_piece
        anchor = piece.p + piece.R @ self._seam_anchor_in_piece
        blade = compose(self.knife.get_pose(), self.points["blade_pose_knife"])
        shift = -normal * float(np.dot(blade.p-anchor, normal))
        if not self._move_ee(self._live_tool_target_to_ee(blade.add_bias(shift, "world")), "kerf_entry"):
            return None
        cut = cut.add_bias(shift, "world")
        end, clearance = self._safe_cut_end(cut)
        self._active_cut_end = end
        self.phase = "cutting"
        if not descend(end, False):
            self.failures.add("continuous_cut_tracking_failed")
            return None
        return cut, end, clearance

    def _contact_grace_steps(self):
        return max(1, int(np.ceil(self.cfg.maximum_grasp_contact_loss_s / self.cfg.sim.dt)))

    def _knife_board_clearance(self, knife_pose=None):
        """Lowest actual knife collision point above the live board plane.

        Using the full collision mesh and an infinite support plane is
        conservative near the board boundary. It also accounts for a curved
        cutting edge below the annotated blade-center frame.
        """
        knife_pose = self.knife.get_pose() if knife_pose is None else knife_pose
        board = self._cutting_board.get_pose()
        vertices_world = self._knife_vertices @ knife_pose.R.T + knife_pose.p
        height = (vertices_world - board.p) @ board.R[:, 2]
        return float(height.min() - self._board_top_local_m)

    def _safe_cut_end(self, cut):
        board = self._cutting_board.get_pose()
        up = cut.R[:, 1]
        up_alignment = float(np.dot(up, board.R[:, 2]))
        if up_alignment < 0.97:
            raise ValueError("CutFrame Y must point away from the cutting board")
        # A detached fruit segment can roll. Its moving root must not raise
        # the cutting endpoint away from the board's support plane.
        rest_banana = self.layout["banana_pose"]
        rest_board = self.layout["poses"]["cutting_board"]
        requested = rest_banana.p + rest_banana.R[:, 2] * self.points["cut_end_height_banana_m"]
        requested_clearance = float(np.dot(requested - rest_board.p, rest_board.R[:, 2]) - self._board_top_local_m)
        clearance = max(self.cfg.cut_board_clearance_m, requested_clearance)
        knife_at_cut = compose(cut, self.points["blade_pose_knife"].inv())
        offset = (clearance - self._knife_board_clearance(knife_at_cut)) / up_alignment
        end = cut.add_bias(up * offset, "world")
        self.metadata["cut_board_target"] = dict(
            minimum_collision_clearance_m=clearance,
            requested_clearance_m=requested_clearance,
            blade_end_pose_wxyz=end.tolist(),
            scope="lowest knife collision point above the board support plane")
        return end, clearance

    def _play_once(self):
        return self.pickup_knife() and self.cut_banana()

    def pickup_knife(self):
        self.phase = "settle"
        self.delay(180)
        self._initial_knife_z = float(self.knife.get_pose().p[2])
        grasp = compose(self.knife.get_pose(), self.points["grasp_pose_knife"])
        ee = self._robot_manager.gripper_center_to_ee(grasp)
        self.metadata["grasp_target_wxyz"] = grasp.tolist()
        if not self.move(self.atom.open_gripper(1.0, gripper_steps=120), tag="open"):
            return False
        if not self._move_ee(ee.add_bias((0, 0, self.points["pregrasp_distance_m"]), "world"), "pregrasp"):
            return False
        if not self._move_ee(ee, "approach_handle"):
            return False
        maximum = 2 * self._robot_manager.gripper_max_qpos
        # Close the free space first, retaining 8 mm clearance around the
        # actual knife mesh in the marked jaw-closing direction.
        local_grasp = self.points["grasp_pose_knife"]
        distances = (self._knife_vertices - local_grasp.p) @ local_grasp.R[:, 1]
        free_opening = min(maximum, 2 * float(np.abs(distances).max()) + .008)
        if free_opening < maximum:
            if not self.move(self.atom.close_gripper(free_opening / maximum, gripper_steps=60), tag="close_handle"):
                return False
        # Contact closure is bounded by solved bilateral normal force.
        for opening in np.arange(free_opening - 0.001, 0.001, -0.001):
            if not self.move(self.atom.close_gripper(float(opening / maximum), gripper_steps=12), tag="close_handle"):
                return False
            forces = self._handle_normal_forces()
            self.metadata.setdefault("grasp_force_ramp", []).append(
                dict(step=self.step_count, commanded_opening_m=float(opening), normal_force_n=forces))
            if min(forces.values()) >= self.cfg.grasp_normal_force_n:
                break
        self.delay(30)
        forces = self._handle_normal_forces()
        self.metadata["grasp_normal_force_n"] = forces
        if not self._bilateral() or min(forces.values()) < self.cfg.grasp_normal_force_n:
            self.failures.add("knife_grasp_force_insufficient")
            return False
        self._knife_to_ee = compose(self.knife.get_pose().inv(), self._robot_manager.get_ee_pose())
        self.metadata["grasp_solved_contact_pairs"] = self.contacts.pairs()
        self.metadata["grasp_opening_m"] = 2 * self._robot_manager.get_gripper_qpos()
        self._held = True
        self._last_bilateral_step = self.step_count
        current = self._robot_manager.get_ee_pose()
        # Leave the open-top rack along a vertical line with fixed wrist
        # orientation. A joint-space plan may arc or rotate between endpoints.
        from .utils.skill import follow
        height = self.points["knife_lift_height_m"]
        lift_speed = self.points.get("pickup_lift_speed_m_s", .015)
        duration = height / lift_speed
        def lift_target(observation, elapsed):
            fraction = min(elapsed / duration, 1.0)
            # Smooth start/end reduces inertial loading on the grip.
            fraction = fraction * fraction * (3 - 2 * fraction)
            return current.add_bias((0, 0, height * fraction), "world")
        self.phase = "pick_up_knife"
        if not self.move(follow(self, lift_target, duration=duration, timeout=8.,
                linear_limit=max(.025, 1.7*lift_speed), angular_limit=.04, velocity_limit=.25,
                phase="pick_up_knife"), tag="pick_up_knife"):
            self.failures.add("knife_lift_tracking_failed")
            return False
        if self._max_knife_lift < self.cfg.minimum_pickup_height_m:
            self.failures.add("knife_not_lifted")
            return False
        self.metadata["pickup_success"] = True
        return True

    def cut_banana(self):
        requested = self.points.get("cut_seam_indices", [self._cut_index])
        for number, index in enumerate(requested):
            self._cut_index = index
            if hasattr(self, "_cut_frames"):
                (self._banana_in_piece, self._cut_in_piece, self._seam_anchor_in_piece,
                    self._seam_normal_in_piece) = self._cut_frames[index]
            self._cut_complete = False
            if not self._cut_one_seam():
                return False
            self.metadata.setdefault("completed_cuts", []).append(index)
            if number + 1 < len(requested):
                # Lift out of the kerf before planning lateral travel.
                current = self._robot_manager.get_ee_pose()
                if not self._move_ee(current.add_bias((0, 0, self.points["cut_approach_distance_m"]), "world"), "cut_retract"):
                    return False
        groups = [[0]]
        for index in range(7):
            if index in self.seams.released_indices:
                groups.append([index + 1])
            else:
                groups[-1].append(index + 1)
        self.metadata["banana_segments"] = groups
        return self._cutting_complete()

    def _live_cut_pose(self):
        # The live fruit point, rather than the original world coordinate,
        # defines both knife orientation and the descent line.
        cut = compose(self.pieces[self._cut_index].get_pose(), self._cut_in_piece)
        if self.points.get("upright_cut", False):
            # Keep the actual seam plane, but choose its upward direction
            # from the board instead of inheriting fruit roll about its axis.
            normal = cut.R[:, 2]
            board_up = self._cutting_board.get_pose().R[:, 2]
            up = board_up - normal * float(np.dot(board_up, normal))
            if np.linalg.norm(up) < .5:
                raise ValueError("Banana seam is too tilted for an upright cut")
            up /= np.linalg.norm(up)
            matrix = cut.to_transformation_matrix()
            matrix[:3, :3] = np.column_stack((np.cross(up, normal), up, normal))
            cut = Pose.from_matrix(matrix)
        return cut

    def _hold_blade_alignment(self, aligned):
        """Actively settle the tool instead of holding an overshooting joint target."""
        from .utils.skill import follow
        previous = None
        stable = 0

        def settled(observation):
            nonlocal previous, stable
            blade = compose(self.knife.get_pose(), self.points["blade_pose_knife"])
            speed = np.inf if previous is None else float(np.linalg.norm(blade.p - previous) / self.cfg.sim.dt)
            previous = blade.p.copy()
            ready = (np.linalg.norm(blade.p - aligned.p) < .0005
                and Rotation.from_matrix(aligned.R @ blade.R.T).magnitude() < .003
                and speed < .002)
            stable = stable + 1 if ready else 0
            return stable >= 24

        return self.move(follow(self, lambda obs, elapsed: self._live_tool_target_to_ee(aligned),
            timeout=8., until=settled, linear_limit=.02, angular_limit=.08,
            velocity_limit=.3, position_gain=6., acceleration_limit=1.5, jerk_limit=15.,
            phase="cut_align"), tag="cut_align")

    def _align_live_cut(self):
        # Planning and settling take time; free fruit can move after the
        # preceding cut. Re-read the seam before descent, at a safe height.
        for attempt in range(3):
            cut = self._live_cut_pose()
            aligned = cut.add_bias(cut.R[:, 1] * .035, "world")
            if not self._move_ee(self._live_tool_target_to_ee(aligned), "cut_align"):
                return None
            if not self._hold_blade_alignment(aligned):
                self.failures.add("cut_alignment_not_settled")
                return None
            live = self._live_cut_pose()
            drift = float(np.linalg.norm(live.p - cut.p))
            angle = float(Rotation.from_matrix(live.R @ cut.R.T).magnitude())
            self.metadata.setdefault("cut_alignment", []).append(dict(
                seam=self._cut_index, step=self.step_count, attempt=attempt,
                target_drift_m=drift, target_rotation_rad=angle,
                blade_pose_wxyz=compose(self.knife.get_pose(), self.points["blade_pose_knife"]).tolist()))
            if drift < .001 and angle < .01:
                end, clearance = self._safe_cut_end(live)
                return live, end, clearance
        self.failures.add("cut_target_not_settled")
        return None

    def _cut_one_seam(self):
        if not self.metadata.get("pickup_success") or self._knife_to_ee is None:
            raise RuntimeError("Pick up the knife before executing the cut")
        self._pending_cut_contact = None
        cut = self._live_cut_pose()
        end, required_clearance = self._safe_cut_end(cut)
        approach = cut.add_bias(cut.R[:, 1] * self.points["cut_approach_distance_m"], "world")
        distance = float(np.dot(approach.p - end.p, cut.R[:, 1]))
        if distance <= 0 or not np.isfinite(distance) or self.cfg.cut_speed_m_s <= 0:
            raise ValueError("Cut stroke must descend toward the board at a positive speed")
        self._planning_exclude_actors = {"knife", *(f"banana_piece_{i}" for i in range(8))}
        if not self._move_ee(self._tool_target_to_ee(approach), "above_banana"):
            return False
        if self.points.get("continuous_cut", False):
            aligned = self._align_live_cut()
            if aligned is None:
                return False
            cut, end, required_clearance = aligned
        stroke_start = self.step_count
        speed = self.cfg.cut_speed_m_s * self.points.get("cut_speed_multiplier", 1.0)
        steps = max(1, int(distance / speed / self.cfg.sim.dt))
        # Each short waypoint is executed by the robot's joint drives. No
        # knife pose writes or grasp attachments occur after reset.
        stride = max(1, int(0.003 / speed / self.cfg.sim.dt))
        entered_kerf = False
        if self.points.get("continuous_cut", False):
            result = self._continuous_cut(cut, end)
            if result is None:
                return False
            cut, end, required_clearance = result
        for index in ([] if self.points.get("continuous_cut", False) else range(stride, steps + stride, stride)):
            fraction = min(index / steps, 1.0)
            target = approach.add_bias(-cut.R[:, 1] * distance * fraction, "world")
            if not self._move_ee(self._tool_target_to_ee(target), "cutting"):
                return False
            # Releasing the rigid seam initiates the cut. Finish the physical
            # descent rather than reporting success at the first blade touch.
            if self.failures:
                return False
            if (self.points.get("enter_kerf_after_release", False) and not entered_kerf
                    and self._cut_index in self.seams.released_indices):
                # The source uses recessed collision faces around a 5 mm kerf.
                # Touch its rim to release the weld, then insert the blade into
                # the opening rather than forcing it through a rigid segment.
                piece = self.pieces[self._cut_index].get_pose()
                normal = piece.R @ self._seam_normal_in_piece
                anchor = piece.p + piece.R @ self._seam_anchor_in_piece
                shift = -normal * float(np.dot(cut.p - anchor, normal))
                blade_now = compose(self.knife.get_pose(), self.points["blade_pose_knife"])
                if not self._move_ee(self._tool_target_to_ee(
                        blade_now.add_bias(shift, "world")), "cutting"):
                    return False
                self.metadata["kerf_entry"] = dict(step=self.step_count, shift_world_m=shift.tolist())
                entered_kerf = True
                cut = cut.add_bias(shift, "world")
                approach = approach.add_bias(shift, "world")
                end, required_clearance = self._safe_cut_end(cut)
                distance = float(np.dot(approach.p - end.p, cut.R[:, 1]))
        if self.points.get("tool_feedback_refinement", False):
            from .utils.skill import follow
            def live_tool_target(observation, elapsed):
                # Correct small physical grip drift using observed poses. The
                # original grasp transform remains the slip-check reference.
                knife_to_ee = compose(self.knife.get_pose().inv(), self._robot_manager.get_ee_pose())
                return compose(compose(end, self.points["blade_pose_knife"].inv()), knife_to_ee)
            def blade_at_end(observation):
                actual = compose(self.knife.get_pose(), self.points["blade_pose_knife"])
                return (np.linalg.norm(actual.p - end.p) < .001
                    and Rotation.from_matrix(end.R @ actual.R.T).magnitude() < .005)
            if not self.move(follow(self, live_tool_target, timeout=5., until=blade_at_end,
                    linear_limit=.006, angular_limit=.04, phase="cutting"), tag="cutting"):
                self.failures.add("cut_tool_tracking_failed")
                return False
        blade = compose(self.knife.get_pose(), self.points["blade_pose_knife"])
        clearance = self._knife_board_clearance()
        transverse = blade.p - end.p
        descent_error = float(np.dot(transverse, cut.R[:, 1]))
        transverse -= cut.R[:, 1] * descent_error
        self._cut_complete = bool(
            self._cut_index in self.seams.released_indices
            and -self.cfg.cut_board_penetration_tolerance_m <= clearance
            <= required_clearance + self.cfg.cut_completion_tolerance_m
            and abs(descent_error) <= self.cfg.cut_completion_tolerance_m
            and np.linalg.norm(transverse) < 0.006
            and abs(float(np.dot(blade.R[:, 2], cut.R[:, 2]))) > 0.97
            and self.step_count - self._last_bilateral_step <= self._contact_grace_steps()
            and not self.failures
        )
        self.metadata["cut_stroke_complete"] = self._cut_complete
        self.metadata["cut_end_actual"] = dict(blade_pose_wxyz=blade.tolist(),
            minimum_collision_clearance_m=clearance,
            descent_error_m=descent_error,
            transverse_error_m=float(np.linalg.norm(transverse)))
        if self._cut_index not in self.seams.released_indices:
            self.failures.add("selected_seam_not_cut")
            return False
        if not self._cut_complete:
            self.failures.add("cut_stroke_incomplete")
            return False
        self.phase = "cut_hold"
        self.delay(60)
        self.metadata["cut_success"] = not self.failures
        self.metadata.setdefault("cut_strokes", []).append(dict(seam=self._cut_index,
            start_step=stroke_start, end_step=self.step_count,
            duration_s=(self.step_count-stroke_start)*self.cfg.sim.dt,
            complete=self._cut_complete, end_actual=self.metadata["cut_end_actual"]))
        return bool(self._cut_complete and not self.failures)

    def step_check(self, observation):
        if self._held:
            if self.metrics["grasp_slip_m"] > self.cfg.maximum_grasp_slip_m:
                self.failures.add("knife_slipped")
            if self.metrics.get("grasp_rotation_slip_rad", 0) > self.cfg.maximum_grasp_rotation_slip_rad:
                self.failures.add("knife_rotated_in_grasp")
            if self.step_count - self._last_bilateral_step > self._contact_grace_steps():
                self.failures.add("knife_grasp_lost")
        return not self.failures

    def final_check(self, observation=None):
        return self._cutting_complete()

    def _cutting_complete(self):
        requested = self.points.get("cut_seam_indices", [self._cut_index])
        return bool(self.metadata.get("pickup_success") and self.metadata.get("cut_success")
            and self._cut_complete and self._cut_index in self.seams.released_indices
            and set(self.seams.released_indices) == set(requested)
            and all(i in self.metadata.get("completed_cuts", []) for i in requested)
            and not self.failures)
