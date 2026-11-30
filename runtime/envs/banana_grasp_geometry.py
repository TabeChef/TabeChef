"""Conservative finger-sweep proposals for grasping existing rigid groups.

These checks use the live USD finger colliders and existing actor meshes. They
do not move actors, establish contact, or certify a physical grasp. Convex hulls
match the current finger/banana collision approximation; using them for a more
concave object is conservative.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from .utils import Pose


def _cloud(points):
    points = np.unique(np.asarray(points, dtype=float), axis=0)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 4 or not np.isfinite(points).all():
        raise ValueError("Expected a finite, volumetric point cloud")
    return points


@dataclass
class FingerGeometry:
    """Collider points in grasp-center coordinates at zero finger displacement."""

    vertices: np.ndarray
    closing_sign: float
    name: str = "finger"

    def __post_init__(self):
        self.vertices = _cloud(self.vertices)
        if self.closing_sign not in (-1., 1.):
            raise ValueError("Parallel finger sign must be -1 or +1")

    def at_opening(self, opening):
        return self.vertices + [0., self.closing_sign * opening, 0.]


def finger_geometry_from_task(task):
    """Read actual meshes, mounting transforms and finger positions from a task.

    The current Franka has local grasp Y as its parallel-jaw axis. Runtime body
    poses supply the right finger's native rotation and every sensor mounting
    offset, rather than assuming a mirrored box for the finger housing.
    """
    from .actor.geometry import extract_geometry

    manager, scene = task._robot_manager, task.scene
    robot = manager.robot
    center = manager.get_gripper_center_pose()
    body_positions = robot.data.body_link_pos_w.torch[0].detach().cpu().numpy()
    body_quaternions = robot.data.body_link_quat_w.torch[0].detach().cpu().numpy()
    q = manager.get_qpos()[0].detach().cpu().numpy()
    root_path = robot.cfg.prim_path.replace("{ENV_REGEX_NS}", scene.env_prim_paths[0])
    root_path = root_path.replace(scene.env_regex_ns, scene.env_prim_paths[0])
    result = []
    for side, sign, joint in (("left", 1., "panda_finger_joint1"), ("right", -1., "panda_finger_joint2")):
        name = f"panda_{side}finger"
        index = list(robot.body_names).index(name)
        matches = [prim for prim in scene.stage.Traverse()
                   if prim.GetName() == name and str(prim.GetPath()).startswith(root_path + "/")]
        if len(matches) != 1:
            raise ValueError(f"Expected one live collider body for {name}, got {len(matches)}")
        vertices, _ = extract_geometry(matches[0], purpose="collision")
        rotation = Rotation.from_quat(body_quaternions[index]).as_matrix()
        world = vertices @ rotation.T + body_positions[index]
        local = (world - center.p) @ center.R
        joint_position = float(q[list(robot.joint_names).index(joint)])
        local[:, 1] -= sign * joint_position
        result.append(FingerGeometry(local, sign, name))
    return tuple(result)


def _equations(points):
    return ConvexHull(_cloud(points)).equations


def _intersection_radius(first, second):
    """Signed common-halfspace ball radius; negative means separated hulls.

    This is an inflation margin, not the Euclidean mesh distance. Requiring a
    negative margin also rejects mere tangency and small clearance candidates.
    """
    equations = np.concatenate((first, second))
    answer = linprog([0., 0., 0., -1.],
        A_ub=np.c_[equations[:, :3], np.ones(len(equations))],
        b_ub=-equations[:, 3], bounds=[(None, None)] * 4, method="highs")
    if not answer.success:
        raise ValueError("Could not solve collider halfspace intersection")
    return float(answer.x[3])


def _contact_opening(finger, target_equations, maximum):
    # x is a point shared by the translated finger and a target member; the
    # largest feasible q is the first contact during symmetric jaw closure.
    finger_eq = _equations(finger.vertices)
    a = np.r_[np.c_[finger_eq[:, :3], -finger_eq[:, 1] * finger.closing_sign],
              np.c_[target_equations[:, :3], np.zeros(len(target_equations))]]
    b = -np.r_[finger_eq[:, 3], target_equations[:, 3]]
    answer = linprog([0., 0., 0., -1.], A_ub=a, b_ub=b,
        bounds=[(None, None)] * 3 + [(0., maximum)], method="highs")
    return float(answer.x[3]) if answer.success else None


def _bilateral_openings(pose, opening, fingers, target_clouds):
    equations = [_equations((points - pose.p) @ pose.R) for points in target_clouds]
    contacts = []
    for finger in fingers:
        candidates = [_contact_opening(finger, eq, opening) for eq in equations]
        candidates = [q for q in candidates if q is not None]
        contacts.append(max(candidates) if candidates else None)
    return contacts


def candidate_clearance(pose, opening, fingers, other_clouds, board_top,
                        approach_height=.16, margin=.001):
    """Check the open fingers' complete vertical descent against neighbours.

    ``other_clouds`` maps obstacle names to world points and must exclude the
    selected group. The board uses an infinite support plane. Arm/palm/path
    clearance still belongs to the motion planner.
    """
    equations = {name: _equations(points) for name, points in other_clouds.items()}
    return _candidate_clearance(pose, opening, fingers, equations, board_top,
                                approach_height, margin)


def _candidate_clearance(pose, opening, fingers, equations, board_top, height, margin):
    clear = True
    checks = []
    for finger in fingers:
        vertices = finger.at_opening(opening) @ pose.R.T + pose.p
        board_clearance = float(vertices[:, 2].min() - board_top)
        sweep = _equations(np.r_[vertices, vertices + [0., 0., height]])
        obstacles = {name: _intersection_radius(sweep, eq) for name, eq in equations.items()}
        passed = board_clearance >= margin and all(radius < -margin for radius in obstacles.values())
        clear &= passed
        checks.append(dict(finger=finger.name, board_clearance_m=board_clearance,
                           obstacle_intersection_radius_m=obstacles, clear=bool(passed)))
    return dict(clear=bool(clear), margin_m=margin, fingers=checks)


def choose_safe_grasp(proposed_pose, opening, target_clouds, other_clouds, fingers,
                      board_top, *, approach_height=.16, margin=.001,
                      shifts=(0., .008, -.008, .012, -.012, .02, -.02),
                      yaw_degrees=(0., 15., -15.)):
    """Search nearby overhead pinches and balance first bilateral contact.

    A candidate must leave both fingers open before touching the target, permit
    closure onto both sides, clear the board, and avoid every supplied neighbour
    during descent. No fixed world coordinates or pre-recorded poses are used.
    Returns ``(grasp_pose, opening_per_finger, diagnostics)`` or raises.
    """
    target_clouds = [_cloud(points) for points in target_clouds]
    if len(fingers) != 2 or {f.closing_sign for f in fingers} != {-1., 1.}:
        raise ValueError("Expected the two opposed parallel fingers")
    fingers = sorted(fingers, key=lambda finger: -finger.closing_sign)
    if not 0. < opening <= .1 or approach_height < 0. or margin < 0.:
        raise ValueError("Invalid opening, sweep height or clearance margin")
    equations = {name: _equations(points) for name, points in other_clouds.items()}
    rejected = []
    for angle in yaw_degrees:
        rotation = Rotation.from_euler("z", angle, degrees=True).as_matrix() @ proposed_pose.R
        for shift in shifts:
            matrix = proposed_pose.to_transformation_matrix().copy()
            matrix[:3, :3] = rotation
            matrix[:3, 3] += shift * rotation[:, 0]
            pose = Pose.from_matrix(matrix)
            contacts = _bilateral_openings(pose, opening, fingers, target_clouds)
            if any(q is None for q in contacts):
                rejected.append(dict(shift_m=shift, yaw_deg=angle, reason="no_bilateral_geometry"))
                continue
            centering = (contacts[0] - contacts[1]) / 2
            if abs(centering) > .004:
                rejected.append(dict(shift_m=shift, yaw_deg=angle, reason="unbalanced_cross_section"))
                continue
            pose = pose.add_bias(pose.R[:, 1] * centering, "world")
            contacts = _bilateral_openings(pose, opening, fingers, target_clouds)
            if any(q is None or q < .002 or q > opening - .002 for q in contacts):
                rejected.append(dict(shift_m=shift, yaw_deg=angle, reason="no_open_approach_clearance"))
                continue
            check = _candidate_clearance(pose, opening, fingers, equations, board_top, approach_height, margin)
            if check["clear"]:
                check.update(long_axis_shift_m=shift, yaw_deg=angle,
                    centering_shift_m=float(centering), first_contact_q_m=contacts,
                    rejected=rejected, scope="geometric proposal; requires physical contact and lift validation")
                return pose, float(opening), check
            rejected.append(dict(shift_m=shift, yaw_deg=angle, reason="sweep_collision", checks=check))
    raise ValueError(f"No clear bilateral grasp in {len(rejected)} local candidates")


def bowl_release_height(relative_points, center_xy, bowl_pose, *, inner_radius=.080,
                        rim_height=.085, margin=.003):
    """Lowest vertical center keeping a point cloud above a hemispherical bowl.

    Points include the held fruit and both fully opened finger colliders. The
    analytic envelope is conservative relative to the inscribed convex shell
    patches: points outside the cavity remain above the rim.
    """
    points = _cloud(relative_points)
    # Mesh vertices alone miss a long finger edge crossing the curved wall:
    # the safe region above the rim plus the cavity is not globally convex.
    # Sample the enclosing hull faces, including finger travel between the
    # closed and open endpoints supplied by the caller.
    hull = ConvexHull(points)
    triangles = points[hull.simplices]
    weights = np.asarray([(i/16., j/16., 1.-(i+j)/16.)
        for i in range(17) for j in range(17-i)])
    points = np.einsum("wi,tij->twj", weights, triangles).reshape(-1, 3)
    # World vertical motion changes all three bowl-local coordinates when
    # the bowl tilts. Find the first forbidden surface encountered descending
    # from above, rather than evaluating the cavity at a fixed local XY.
    direction = np.asarray(bowl_pose.R[2, :])
    if direction[2] <= 1e-6:
        raise ValueError("Serving bowl opening must face upward for vertical release")
    world = points + np.r_[center_xy, 0.]
    local = (world - bowl_pose.p) @ bowl_pose.R
    plane = rim_height + margin
    height = (plane - local[:, 2]) / direction[2]
    at_plane = local + height[:, None] * direction
    radius = inner_radius - margin
    inside = np.linalg.norm(at_plane[:, :2], axis=1) < radius
    # Above the opening plane is safe. Below it only the shrunken spherical
    # cavity is safe; the lower intersection terminates its connected interval.
    offset = local[inside] - np.array([0., 0., plane])
    projection = offset @ direction
    discriminant = projection**2 - (offset**2).sum(axis=1) + radius**2
    height[inside] = -projection - np.sqrt(np.maximum(0., discriminant))
    return float(height.max())


def palm_geometry_from_task(task):
    """Conservative hand-only colliders in the current grasp-center frame.

    Finger subtrees are excluded because their variable openings are swept
    separately. USD capsules use a conservative enclosing box, including both
    hemispherical caps; all child mounting transforms and the live hand pose
    are retained. No simulator state is modified.
    """
    from pxr import UsdGeom
    from .actor.geometry import geometry_prims, _triangulate

    manager, scene = task._robot_manager, task.scene
    robot = manager.robot
    center = manager.get_gripper_center_pose()
    root_path = robot.cfg.prim_path.replace("{ENV_REGEX_NS}", scene.env_prim_paths[0])
    root_path = root_path.replace(scene.env_regex_ns, scene.env_prim_paths[0])
    matches = [prim for prim in scene.stage.Traverse()
               if prim.GetName() == "panda_hand" and str(prim.GetPath()).startswith(root_path + "/")]
    if len(matches) != 1:
        raise ValueError(f"Expected one live panda_hand body, got {len(matches)}")
    hand = matches[0]
    cache = UsdGeom.XformCache()
    inverse = cache.GetLocalToWorldTransform(hand).GetInverse()
    clouds = []
    for prim in geometry_prims(hand, purpose="collision"):
        relative_parts = str(prim.GetPath().MakeRelativePath(hand.GetPath())).split("/")
        if any(name in relative_parts for name in ("panda_leftfinger", "panda_rightfinger")):
            continue
        if prim.IsA(UsdGeom.Capsule):
            capsule = UsdGeom.Capsule(prim)
            radius = float(capsule.GetRadiusAttr().Get())
            height = float(capsule.GetHeightAttr().Get())
            axis = capsule.GetAxisAttr().Get()
            if axis not in ("X", "Y", "Z") or radius <= 0. or height < 0.:
                raise ValueError(f"Invalid hand capsule: {prim.GetPath()}")
            extent = np.full(3, radius)
            extent[("X", "Y", "Z").index(axis)] += height / 2
            points = np.asarray([[x, y, z] for x in (-1., 1.)
                                 for y in (-1., 1.) for z in (-1., 1.)]) * extent
        else:
            points, _ = _triangulate(prim)
        transform = np.asarray(cache.GetLocalToWorldTransform(prim) * inverse)
        clouds.append(points @ transform[:3, :3] + transform[3, :3])
    if not clouds:
        raise ValueError("No enabled palm colliders found")
    index = list(robot.body_names).index("panda_hand")
    position = robot.data.body_link_pos_w.torch[0, index].detach().cpu().numpy()
    quaternion = robot.data.body_link_quat_w.torch[0, index].detach().cpu().numpy()
    rotation = Rotation.from_quat(quaternion).as_matrix()
    world = np.concatenate(clouds) @ rotation.T + position
    return _cloud((world - center.p) @ center.R)


def plan_particle_pinch(
    points, neighbours, fingers, hand_rotation, gel_offset, pad_size, board_top, spacing,
    max_opening=0.039, required_load_n=0.0,
):
    """Find opposing pressure patches with small torque about the fruit COM."""
    from .actor.banana_mpm import GEL_STIFFNESS_PER_AREA
    from .banana_serving import top_down_pose

    q = _cloud(points)
    com = q.mean(0)
    half_width, half_height = np.array(pad_size) / 2
    candidates = []
    for angle in np.linspace(0.0, np.pi, 60, endpoint=False):
        axis = np.array([np.cos(angle), np.sin(angle), 0.0])
        # The open hand repeatedly traverses from the board (-Y) to the
        # bowl (+Y). Use a consistent jaw convention for that traverse:
        # choosing the nearest yaw after each release can accumulate a
        # half-turn at the wrist even though the opposing patches agree.
        if axis[1] > 1.e-8 or (abs(axis[1]) <= 1.e-8 and axis @ hand_rotation[:, 1] < 0):
            axis *= -1
        pose = top_down_pose(com, axis)
        rot = pose.R
        local = (q - com) @ rot
        lowest = min((f.at_opening(max_opening) @ rot.T)[:, 2].min() for f in fingers)
        z_min = board_top - lowest + (rot @ gel_offset)[2] + 0.002
        for along in (0.0, -0.004, 0.004, -0.008, 0.008):
            for z in (max(com[2], z_min), max(com[2], z_min) + 0.003):
                local_z = com[2] - z
                patch = (np.abs(local[:, 0] - along) < half_width - spacing / 2) & (
                    np.abs(local[:, 2] - local_z) < half_height - spacing / 2
                )
                if np.count_nonzero(patch) < 10:
                    continue
                points_in_patch = local[patch]
                # A protruding grain at the pad rim can hit before the
                # central patch. Include that rim when predicting depth,
                # but credit load only to cells definitely under the pad.
                rim = (np.abs(local[:, 0] - along) <= half_width + .0005) & (
                    np.abs(local[:, 2] - local_z) <= half_height + .0005
                )
                rim_y = local[rim, 1]
                ends, pressure, capacities = [], [], []
                cells = np.floor((points_in_patch[:, [0, 2]] - [along, local_z] +
                                  [half_width, half_height]) / spacing).astype(int)
                for side in (-1, 1):
                    distance = points_in_patch[:, 1] * side
                    end = distance.max()
                    weight = np.maximum(0.0, 1.0 - (end - distance) / (0.55 * spacing))
                    pressure.append(np.average(points_in_patch[:, [0, 2]], axis=0, weights=weight))
                    ends.append(side * end)
                    # Use the same finite-area elastic gel model as the live
                    # controller. Prefer patches that carry the intended load
                    # before the deepest surface cell compresses by 2 mm.
                    ordered = np.argsort(-distance)
                    _, first = np.unique(cells[ordered], axis=0, return_index=True)
                    first_touch = np.max(side * rim_y)
                    compression = np.maximum(0., .002 - (first_touch - distance[ordered[first]]))
                    capacities.append(float(compression.sum() * spacing**2 * GEL_STIFFNESS_PER_AREA))
                lo, hi = ends
                opening = (hi - lo) / 2 + 0.007
                if opening > max_opening:
                    continue
                left, right = np.asarray(pressure)
                center = com + along * rot[:, 0] + 0.5 * (hi + lo) * axis
                center[2] = z
                # Mismatched pressure centers create a couple on closure.
                # An offset from the mass center adds a moment under gravity.
                score = (
                    np.linalg.norm(left - right)
                    + 0.30 * abs(left[0] + right[0])
                    + 0.3 * abs(lo + hi)
                    + 0.10 * abs(along)
                )
                shortfall = max(0., required_load_n - min(capacities))
                candidates.append((shortfall, score, center, rot, opening))
    equations = {name: _equations(vertices) for name, vertices in neighbours.items()}
    for shortfall, score, center, rotation, opening in sorted(candidates, key=lambda c: c[:2]):
        matrix = np.eye(4)
        matrix[:3, :3] = rotation
        matrix[:3, 3] = center - rotation @ gel_offset
        pose = Pose.from_matrix(matrix)
        check = _candidate_clearance(pose, opening, fingers, equations, board_top, 0.16, 0.001)
        if check["clear"]:
            check.update(pressure_offset_score_m=float(score), predicted_load_shortfall_n=float(shortfall))
            return pose, opening, check
    raise ValueError("No opposed particle patches with clear board and neighbour approach")
