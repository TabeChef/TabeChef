"""Physical bowl placement and welded-banana-group transfer skills.

The controller only commands robot joints. Groups are views of the existing
actors, never replacement rigid bodies or grasp attachments.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from .utils import Pose
from .utils.skill import follow


def world_vertices(actors, meshes=None):
    """Concatenate existing actor meshes in world coordinates."""
    rows = []
    for actor in actors:
        vertices = actor.collision_mesh()[0] if meshes is None else meshes[actor.cfg.name]
        pose = actor.get_pose()
        rows.append(np.asarray(vertices) @ pose.R.T + pose.p)
    return np.concatenate(rows)


def top_down_pose(point, closing_axis):
    closing = np.asarray(closing_axis, dtype=float).copy()
    closing[2] = 0.
    closing /= np.linalg.norm(closing)
    down = np.array([0., 0., -1.])
    matrix = np.eye(4)
    matrix[:3, :3] = np.column_stack((np.cross(closing, down), closing, down))
    matrix[:3, 3] = point
    return Pose.from_matrix(matrix)


def plan_group_grasp(points, board_top, maximum_opening=.08):
    """Choose an overhead pinch across the narrow horizontal group dimension.

    This is a geometric proposal. Real bilateral contacts and physical lift
    must pass separately; this function never declares a grasp successful.
    """
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("Expected finite Nx3 group vertices")
    unique = np.unique(points, axis=0)
    centered = unique[:, :2] - unique[:, :2].mean(0)
    _, axes = np.linalg.eigh(centered.T @ centered)
    long_axis = axes[:, -1]
    closing = np.r_[-long_axis[1], long_axis[0], 0.]
    tangent = np.cross(closing, [0., 0., -1.])
    projections = np.column_stack((unique @ tangent, unique @ closing, unique[:, 2]))
    lower, upper = projections.min(0), projections.max(0)
    width = float(upper[1] - lower[1])
    if width + .008 > maximum_opening:
        raise ValueError(f"Group width {width:.4f} m exceeds clear gripper opening")
    center = tangent * ((lower[0] + upper[0]) / 2) + closing * ((lower[1] + upper[1]) / 2)
    # Place the active pad above the board while staying near the fruit COM.
    center[2] = max(float(board_top) + .019, (lower[2] + upper[2]) / 2 + .003)
    if center[2] > upper[2] + .004:
        raise ValueError("Group is too shallow for a clear overhead pad grasp")
    return top_down_pose(center, closing), min(maximum_opening / 2, (width + .012) / 2)


def containment(points, bowl_pose, interior_radius=.080, outer_radius=.085):
    local = (np.asarray(points) - bowl_pose.p) @ bowl_pose.R
    center = (local.min(0) + local.max(0)) / 2
    center_radius = float(np.linalg.norm(center[:2]))
    outer = float(np.linalg.norm(local[:, :2], axis=1).max())
    bottom = float(local[:, 2].min())
    return dict(center_radius_m=center_radius, maximum_radius_m=outer,
        minimum_local_z_m=bottom, maximum_local_z_m=float(local[:, 2].max()),
        inside=bool(center_radius < interior_radius - .005 and outer < outer_radius + .005 and bottom > -.002))


def supported_groups(pairs, groups, bowl_name="bowl"):
    """Bowl support may pass through an already placed welded group."""
    names_to_group = {f"banana_piece_{piece}": group for group, pieces in enumerate(groups) for piece in pieces}
    supported, edges = set(), {i: set() for i in range(len(groups))}
    for pair in pairs:
        found = {group for name, group in names_to_group.items()
                 if any(f"/{name}/" in path for path in pair)}
        if any(f"/{bowl_name}/" in path for path in pair):
            supported.update(found)
        for group in found:
            edges[group].update(found - {group})
    for _ in groups:
        supported.update(other for group in tuple(supported) for other in edges[group])
    return supported


class ServingController:
    """Use existing scene actors and task observers for all serving phases."""
    def __init__(self, task, fruit_actors=None):
        self.task = task
        self.robot = task._robot_manager
        self.groups = tuple(tuple(g) for g in getattr(task, "serving_groups", ((0, 1), (2, 3), (4, 5), (6, 7))))
        self.meshes = {actor.cfg.name: np.asarray(actor.collision_mesh()[0])
                       for actor in (task.bowl, *(task.pieces if fruit_actors is None else fruit_actors))}
        self.report = task.metadata.setdefault("serving", {"transfers": []})
        self.active = []
        self.opening = float(self.robot.gripper_max_qpos)
        self.target_force = 0.
        self.force_ceiling = 0.
        self.held = False
        self.last_loaded_step = task.step_count
        self.relative_at_grasp = None
        self.filtered = np.zeros(2)

    def option(self, name, default):
        return getattr(self.task.cfg, name, default)

    def fail(self, reason):
        self.task.failures.add(reason)
        self.report["failure"] = reason
        self.report["failed_phase"] = self.task.phase
        return False

    def select(self, actors, target_force, ceiling):
        self.active = list(actors)
        self.target_force, self.force_ceiling = float(target_force), float(ceiling)
        self.filtered[:] = 0.
        names = [a.cfg.name for a in actors]
        self.task.set_tactile_targets(names)
        self.task._planning_exclude_actors = {"knife", *names}

    def forces(self):
        from isaaclab_newton.physics import NewtonManager
        contacts = self.task.contacts
        contacts._solved_step = -1
        contacts.pairs()
        data = contacts._force_contacts
        count = int(data.rigid_contact_count.numpy()[0])
        forces = data.force.numpy()[:count, :3]
        normals = data.rigid_contact_normal.numpy()[:count]
        left, right = data.rigid_contact_shape0.numpy()[:count], data.rigid_contact_shape1.numpy()[:count]
        labels = NewtonManager.get_model().shape_label
        loads = np.zeros(2)
        names = [a.cfg.name for a in self.active]
        for i, (a, b) in enumerate(zip(left, right)):
            if a < 0 or b < 0:
                continue
            pair = (labels[a], labels[b])
            if not any(any(f"/{name}/" in path for path in pair) for name in names):
                continue
            load = max(0., -float(np.dot(forces[i], normals[i])))
            for side, finger in enumerate(("panda_leftfinger", "panda_rightfinger")):
                if any(finger in path and "/XenseWS/Collision/" in path for path in pair):
                    loads[side] += load
        if not np.isfinite(loads).all():
            raise RuntimeError("Nonfinite serving contact force")
        self.filtered = .65 * self.filtered + .35 * loads
        self.task.metrics["serving_pad_force_n"] = loads.tolist()
        return loads

    def feedback(self):
        loads = self.forces()
        if loads.max() > self.force_ceiling:
            raise RuntimeError("serving_pad_force_limit")
        self.opening = float(np.clip(self.opening + np.clip(
            .000015 * (self.filtered.min() - self.target_force), -.00004, .00004),
            0., self.robot.gripper_max_qpos))
        self.robot.set_gripper(self.opening)
        if self.held:
            if loads.min() > .15:
                self.last_loaded_step = self.task.step_count
            if self.task.step_count - self.last_loaded_step > round(.25 / self.task.cfg.sim.dt):
                raise RuntimeError("serving_grasp_contact_lost")
            relative = self.active[0].get_pose().inv().to_transformation_matrix() @ self.robot.get_gripper_center_pose().to_transformation_matrix()
            drift = float(np.linalg.norm(relative[:3, 3] - self.relative_at_grasp[:3, 3]))
            angle = float(Rotation.from_matrix(relative[:3, :3] @ self.relative_at_grasp[:3, :3].T).magnitude())
            self.task.metrics.update(serving_grasp_slip_m=drift, serving_grasp_rotation_rad=angle)
            if drift > self.option("serving_maximum_slip_m", .025) or angle > self.option("serving_maximum_rotation_rad", .5):
                raise RuntimeError("serving_grasp_slipped")
        return loads

    def move_center(self, target, phase, *, planned=False, feedback=False):
        self.task.phase = phase
        ee = self.robot.gripper_center_to_ee(target)
        if planned and not feedback:
            return self.task._move_ee(ee, phase)
        start = self.robot.get_gripper_center_pose()
        distance = float(np.linalg.norm(target.p - start.p))
        linear_speed = min(self.option("serving_speed_m_s", .035), .06) if phase.startswith("bowl_") else self.option("serving_speed_m_s", .035)
        angular_speed = self.option("serving_angular_speed_rad_s", .15)
        rotation_delta = Rotation.from_matrix(target.R @ start.R.T).as_rotvec()
        duration = max(.35, 1.5 * distance / linear_speed,
            1.5 * float(np.linalg.norm(rotation_delta)) / angular_speed)
        stable = 0
        previous = None
        def trajectory(observation, elapsed):
            if feedback:
                self.feedback()
            fraction = np.clip(elapsed / duration, 0., 1.)
            blend = fraction * fraction * (3 - 2 * fraction)
            rotation = Rotation.from_rotvec(blend * rotation_delta).as_matrix() @ start.R
            matrix = np.eye(4)
            matrix[:3, :3] = rotation
            matrix[:3, 3] = start.p + blend * (target.p - start.p)
            return self.robot.gripper_center_to_ee(Pose.from_matrix(matrix))
        def arrived(observation):
            nonlocal stable, previous
            actual = self.robot.get_gripper_center_pose()
            speed = np.inf if previous is None else np.linalg.norm(actual.p - previous) / self.task.cfg.sim.dt
            previous = actual.p.copy()
            ready = (np.linalg.norm(actual.p - target.p) < .0015
                and Rotation.from_matrix(target.R @ actual.R.T).magnitude() < .015 and speed < .004)
            self.task.metrics["serving_motion_error_m"] = float(np.linalg.norm(actual.p-target.p))
            stable = stable + 1 if ready else 0
            return stable >= 6
        reached = self.task.move(follow(self.task, trajectory, duration=duration, timeout=6., until=arrived,
            linear_limit=linear_speed, angular_limit=angular_speed,
            velocity_limit=.35, position_gain=5., acceleration_limit=1.5, jerk_limit=15., phase=phase), tag=phase)
        self.report.setdefault("motion_checks", []).append(dict(phase=phase, target=target.tolist(),
            actual=self.robot.get_gripper_center_pose().tolist(), reached=bool(reached)))
        return bool(reached) or self.fail(phase + "_tracking_failed")

    def open_gripper(self, phase, steps=None):
        self.task.phase = phase
        self.held = False
        start = float(self.robot.get_gripper_qpos())
        target = float(self.robot.gripper_max_qpos)
        # Clear-open and the next grasp previously each spent a full second
        # commanding an already open hand. Only skip when it is also unloaded.
        if abs(target-start) < .0015 and self.forces().max() < .05:
            self.opening = target
            self.robot.set_gripper(target)
            return not self.task.failures
        if steps is None:
            steps = max(1, round(.3 / self.task.cfg.sim.dt))
        for i in range(steps):
            self.opening = start + (self.robot.gripper_max_qpos - start) * (i + 1) / steps
            self.robot.set_gripper(self.opening)
            self.task.delay(1)
        return not self.task.failures

    def close_gripper(self, phase):
        self.task.phase = phase
        stable = 0
        for _ in range(round(8. / self.task.cfg.sim.dt)):
            loads = self.forces()
            if loads.max() > self.force_ceiling:
                return self.fail("serving_pad_force_limit")
            if self.filtered.min() >= .8 * self.target_force:
                stable += 1
            else:
                stable = 0
            if stable >= 24:
                self.held = True
                self.last_loaded_step = self.task.step_count
                self.relative_at_grasp = (self.active[0].get_pose().inv().to_transformation_matrix()
                    @ self.robot.get_gripper_center_pose().to_transformation_matrix())
                return True
            # Traverse clear air quickly, retaining the original contact
            # approach rate as soon as either pad starts carrying force.
            decrement = .000075 if max(loads.max(), self.filtered.max()) < .1 else .000025
            self.opening = max(0., self.opening - decrement)
            self.robot.set_gripper(self.opening)
            self.task.delay(1)
        return self.fail("serving_no_bilateral_grasp")

    def settle(self, actors, seconds=2.):
        from collections import deque
        # Keep the same half-second observation interval as the final checks,
        # but stop waiting once that complete interval is already quiet.
        window = max(2, round(.5 / self.task.cfg.sim.dt))
        samples = deque(maxlen=window)
        drift = float("inf")
        for _ in range(max(window, round(seconds / self.task.cfg.sim.dt))):
            self.task.delay(1)
            samples.append(np.concatenate([a.get_pose().p for a in actors]))
            if len(samples) == window:
                drift = float(np.max(np.ptp(np.asarray(samples), axis=0)))
                if drift < .001:
                    break
        return drift

    def place_bowl(self):
        try:
            return self._place_bowl()
        except Exception as exc:
            self.report["exception"] = f"{type(exc).__name__}: {exc}"
            return self.fail("bowl_placement_failed")

    def _place_bowl(self):
        bowl = self.task.bowl
        self.select([bowl], self.option("serving_bowl_force_n", 8.), self.option("serving_bowl_force_ceiling_n", 20.))
        pose = bowl.get_pose()
        # Pinch the rear-left rim sector, clear of the container lid and wall.
        # The 21 cm approach remains inside the arm workspace; 23 cm did not.
        local = np.asarray(self.option("serving_bowl_rim_local", (.0714471, .04125, .082)))
        rim = pose.p + pose.R @ local
        # The pinch axis is unsigned geometrically, but its sign changes the
        # wrist by pi. Choose the near-side approach without winding joint 7
        # against its limit during the descent into the container.
        grasp = top_down_pose(rim, -(pose.R @ np.r_[local[:2], 0.]))
        if not self.open_gripper("bowl_open"):
            return False
        if not self.move_center(grasp.add_bias((0, 0, self.option("serving_bowl_approach_m", .21)), "world"), "bowl_above", planned=True):
            return False
        self.opening = min(self.option("serving_bowl_opening_m", .012), self.robot.gripper_max_qpos)
        self.robot.set_gripper(self.opening)
        self.task.delay(60)
        if not self.move_center(grasp, "bowl_descend") or not self.close_gripper("bowl_grasp"):
            return False
        before = world_vertices([bowl], self.meshes)[:, 2].min()
        current = self.robot.get_gripper_center_pose()
        if not self.move_center(current.add_bias((0, 0, self.option("serving_bowl_lift_m", .210)), "world"), "bowl_lift", feedback=True):
            return False
        lifted = world_vertices([bowl], self.meshes)[:, 2].min()
        self.report["bowl_lift_m"] = float(lifted - before)
        if lifted - before < .19:
            return self.fail("bowl_not_clear_of_container")
        destination = np.asarray(self.option("serving_bowl_position", (.47, .10, 0.)))
        current = self.robot.get_gripper_center_pose()
        target = current.add_bias(np.r_[destination[:2] - bowl.get_pose().p[:2], 0.], "world")
        if not self.move_center(target, "bowl_transfer", feedback=True):
            return False
        bottom = world_vertices([bowl], self.meshes)[:, 2].min()
        target = self.robot.get_gripper_center_pose().add_bias((0, 0, destination[2] + .002 - bottom), "world")
        if not self.move_center(target, "bowl_lower", feedback=True):
            return False
        if not self.open_gripper("bowl_release"):
            return False
        if not self.move_center(self.robot.get_gripper_center_pose().add_bias((0, 0, .18), "world"), "bowl_retreat"):
            return False
        drift = self.settle([bowl], 2.)
        bottom = float(world_vertices([bowl], self.meshes)[:, 2].min())
        released = self.forces().max() < .05
        positioned = np.linalg.norm(bowl.get_pose().p[:2] - destination[:2]) < .025
        self.report["bowl_placement"] = dict(bottom_z_m=bottom, position_range_m=drift,
            released=bool(released), positioned=bool(positioned))
        passed = positioned and released and drift < .001 and abs(bottom - destination[2]) < .006
        self.report["bowl_placement_success"] = bool(passed)
        self.task.metadata["bowl_place_success"] = bool(passed)
        return bool(passed) or self.fail("bowl_not_stably_placed")

    def transfer_bananas(self):
        try:
            return self._transfer_bananas()
        except Exception as exc:
            self.report["exception"] = f"{type(exc).__name__}: {exc}"
            return self.fail("banana_transfer_failed")

    def _transfer_bananas(self):
        if not self.report.get("bowl_placement_success"):
            return self.fail("bowl_not_ready_for_serving")
        if set(self.task.seams.released_indices) != {1, 3, 5}:
            return self.fail("four_cut_groups_not_ready")
        offsets = {0: (0., 0.), 3: (0., 0.), 2: (.025, .02), 1: (-.02, .02)}
        for index in self.option("serving_group_order", (3, 1, 2, 0)):
            actors = [self.task.pieces[i] for i in self.groups[index]]
            names = [a.cfg.name for a in actors]
            self.select(actors, self.option("serving_fruit_force_n", 2.), self.option("serving_fruit_force_ceiling_n", 14.))
            if not self.open_gripper(f"banana_{index}_open"):
                return False
            cloud = world_vertices(actors, self.meshes)
            before = float(cloud[:, 2].min())
            board = self.task._cutting_board.get_pose()
            board_top = board.p[2] + self.task._board_top_local_m
            grasp, self.opening = plan_group_grasp(cloud, board_top, 2 * self.robot.gripper_max_qpos)
            # Pick the equivalent jaw-axis sign nearest the current wrist,
            # then reject open-finger sweeps through neighbouring pieces.
            if np.dot(grasp.R[:, 1], self.robot.get_gripper_center_pose().R[:, 1]) < 0:
                matrix = grasp.to_transformation_matrix()
                matrix[:3, :2] *= -1
                grasp = Pose.from_matrix(matrix)
            from .banana_grasp_geometry import choose_safe_grasp, finger_geometry_from_task
            others = {a.cfg.name: world_vertices([a], self.meshes)
                for a in self.task.pieces if a.cfg.name not in names}
            grasp, self.opening, sweep = choose_safe_grasp(grasp, self.opening,
                [world_vertices([a], self.meshes) for a in actors], others,
                finger_geometry_from_task(self.task), board_top)
            self.report.setdefault("grasp_sweep_checks", []).append(dict(group=index, **sweep))
            self.report.setdefault("grasp_plans", []).append(dict(group=index, members=names, target=grasp.tolist(), opening_m=self.opening))
            grasp_opening = self.opening
            self.robot.set_gripper(self.opening)
            if not self.move_center(grasp.add_bias((0, 0, .16), "world"), f"banana_{index}_above", planned=True):
                return False
            if not self.move_center(grasp, f"banana_{index}_descend") or not self.close_gripper(f"banana_{index}_grasp"):
                return False
            current = self.robot.get_gripper_center_pose()
            if not self.move_center(current.add_bias((0, 0, self.option("serving_fruit_lift_m", self.option("serving_lift_m", .15))), "world"), f"banana_{index}_lift", feedback=True):
                return False
            cloud = world_vertices(actors, self.meshes)
            lift = float(cloud[:, 2].min() - before)
            if lift < .08:
                return self.fail(f"banana_{index}_not_physically_lifted")
            bowl = self.task.bowl.get_pose()
            offset = bowl.R @ np.r_[offsets[index], 0.]
            destination = bowl.p[:2] + offset[:2]
            center = (cloud.min(0) + cloud.max(0)) / 2
            target = self.robot.get_gripper_center_pose().add_bias(np.r_[destination - center[:2], 0.], "world")
            if not self.move_center(target, f"banana_{index}_transfer", feedback=True):
                return False
            if index == 0:
                # Span the lower NW/SE supports rather than the tall NE stack.
                # Rotation is performed above the bowl before recomputing the
                # group's center and controlled release height.
                current = self.robot.get_gripper_center_pose()
                matrix = current.to_transformation_matrix()
                matrix[:3, :3] = Rotation.from_euler("z", self.option("serving_long_group_yaw_degrees", 90.), degrees=True).as_matrix() @ current.R
                if not self.move_center(Pose.from_matrix(matrix), f"banana_{index}_orient", feedback=True):
                    return False
                cloud = world_vertices(actors, self.meshes)
                center = (cloud.min(0)+cloud.max(0))/2
                target = self.robot.get_gripper_center_pose().add_bias(np.r_[destination-center[:2], 0.], "world")
                if not self.move_center(target, f"banana_{index}_center", feedback=True):
                    return False
            bowl_cloud = world_vertices([self.task.bowl], self.meshes)
            rim = float(bowl_cloud[:, 2].max())
            cloud = world_vertices(actors, self.meshes)
            placed = [piece for item in self.report["transfers"] for piece in self.groups[item["group"]]]
            pile = max([float(world_vertices([self.task.pieces[i]], self.meshes)[:, 2].max()) for i in placed], default=rim)
            from .banana_grasp_geometry import bowl_release_height, palm_geometry_from_task
            current = self.robot.get_gripper_center_pose()
            release_opening = self.robot.gripper_max_qpos
            finger_cloud = np.concatenate([f.at_opening(q) @ current.R.T
                for f in finger_geometry_from_task(self.task)
                for q in (self.opening, release_opening)])
            relative_cloud = np.r_[finger_cloud, palm_geometry_from_task(self.task) @ current.R.T, cloud-current.p]
            release_center_z = max(
                bowl_release_height(relative_cloud, current.p[:2], bowl),
                rim + .010 - float(finger_cloud[:, 2].min()))
            if placed:
                release_center_z = max(release_center_z, pile+.008-(cloud[:, 2].min()-current.p[2]))
            self.report.setdefault("release_plans", []).append(dict(group=index,
                center_z_m=release_center_z, fruit_bottom_z_m=release_center_z+cloud[:, 2].min()-current.p[2]))
            target = current.add_bias((0, 0, release_center_z-current.p[2]), "world")
            if not self.move_center(target, f"banana_{index}_deposit", feedback=True):
                return False
            # The entire open-finger sweep is above the rim. Release fully
            # before retreat, keeping the physical contact checks below.
            self.task.phase = f"banana_{index}_release"
            self.held = False
            initial_opening = float(self.robot.get_gripper_qpos())
            release_steps = max(1, round(.15 / self.task.cfg.sim.dt))
            for tick in range(release_steps):
                self.opening = initial_opening+(release_opening-initial_opening)*(tick+1)/release_steps
                self.robot.set_gripper(self.opening)
                self.task.delay(1)
            # Allow the position actuator and falling fruit to clear after
            # the rapid jaw command, while holding the same safe opening.
            self.task.delay(round(.5 / self.task.cfg.sim.dt))
            # A released piece may lean against one open finger while
            # supported by the bowl/pile. Retreat clears that unilateral
            # contact; reject a persistent bilateral pinch here, and retain
            # the strict zero-contact check after retreat and settling.
            if self.forces().min() >= .05:
                return self.fail(f"banana_{index}_release_contact_remains")
            if not self.move_center(self.robot.get_gripper_center_pose().add_bias((0, 0, .15), "world"), f"banana_{index}_retreat"):
                return False
            if not self.open_gripper(f"banana_{index}_clear_open"):
                return False
            drift = self.settle(actors, 2.)
            check = containment(world_vertices(actors, self.meshes), self.task.bowl.get_pose())
            support = index in supported_groups(self.task.contacts.pairs(), self.groups)
            released = self.forces().max() < .05
            check.update(group=index, physically_lifted_m=lift, position_range_m=drift,
                supported_by_bowl=bool(support), released=bool(released))
            self.report["transfers"].append(check)
            if not (check["inside"] and support and released and drift < .002):
                return self.fail(f"banana_{index}_not_stably_in_bowl")
            self.task.metadata.setdefault("served_groups", []).append(list(self.groups[index]))
        drift = self.settle(self.task.pieces, 2.)
        support = supported_groups(self.task.contacts.pairs(), self.groups)
        checks = [containment(world_vertices([self.task.pieces[i] for i in group], self.meshes), self.task.bowl.get_pose()) for group in self.groups]
        self.report["final_containment"] = checks
        passed = support == set(range(4)) and all(c["inside"] for c in checks) and drift < .002
        self.report["all_four_in_bowl"] = bool(passed)
        return bool(passed) or self.fail("four_groups_not_stably_in_bowl")
