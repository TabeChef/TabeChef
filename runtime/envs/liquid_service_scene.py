"""Tabletop assets and coffee-style Warp fluid for ScoopSoup and PourTea."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import trimesh
from pxr import Gf, Usd, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation
import warp as wp

from envs.coffee.coffee_deformable_fluid import _surface_motion
from envs.coffee.coffee_fluid import ExtractionFluid


ASSETS = Path(__file__).resolve().parents[1] / "assets"
TABLE = ASSETS / "scenes/white_stone_table/table_white_cloud.usda"
TABLE_POSITION = (0.555, 0, 0)
RICE_POSITION = (0.62, 0.11, 0)
COOKER_YAW_DEG = 20.
BOWL_SCALE = .85
BOWL_POSITION = (0.45, -0.18, -.001 * BOWL_SCALE)
LADLE_POSITION = (0.325, 0.115, 0.001)
LADLE_YAW_DEG = -110.
# Franka faces +X, so its right-hand side is -Y.
KETTLE_POSITION = (0.52, -0.16, 0)
CUP_POSITION = (0.52, 0.16, 0)
KETTLE_YAW_DEG = -90.
CUP_YAW_DEG = 90.
KETTLE_OUTLET = np.array([-.1142, 0., .1311])
KETTLE_LIP_SLOPE = .125
KETTLE_CENTER = (-0.0067, 0.0002)
KETTLE_CAVITY = np.array([
    [.004, .045], [.007, .055], [.012, .063], [.022, .071],
    [.036, .078], [.050, .080], [.065, .079], [.085, .073],
    [.100, .066], [.115, .057], [.130, .047], [.135, .044],
])
# Sections of D00572 at constant Z, measured across the wall and the lumen.
# Columns are height, center X, radius X, radius Y.
SPOUT_WALL = np.array([
    [.049, -.079, .021, .022], [.068, -.086, .019, .022],
    [.084, -.0917, .0141, .0215], [.099, -.0908, .0168, .0152],
    [.111, -.0994, .0125, .0126], [.120, -.1053, .0121, .0106],
    [.126, -.1103, .0122, .0095], [.1311, -.1142, .0122, .0091],
])
SPOUT_LUMEN = np.array([
    [.053, -.077, .016, .016], [.069, -.084, .015, .016],
    [.084, -.092, .0121, .0186], [.099, -.0929, .0135, .0138],
    [.111, -.0996, .0107, .0111], [.120, -.1052, .0102, .0092],
    [.126, -.1101, .0099, .0081], [.1311, -.1142, .0098, .0073],
    [.142, -.1220, .0098, .0073],
])

SOUP_ASSETS = ASSETS / "objects/long_task/ScoopSoup"
TEA_ASSETS = ASSETS / "objects/skill_task/PourTea"


@dataclass(frozen=True)
class Liquid:
    name: str
    viscosity: float
    color: tuple[float, float, float]
    radius: float
    depth: float
    center: tuple[float, float, float]
    spacing: float


@dataclass(frozen=True)
class Asset:
    path: Path
    position: tuple[float, float, float]
    yaw_deg: float = 0.
    scale: float = 1.

    def pose(self):
        return Pose.at(self.position, self.yaw_deg)

    def open(self):
        stage = Usd.Stage.Open(str(self.path))
        if (not stage or not stage.GetDefaultPrim()
                or UsdGeom.GetStageUpAxis(stage) != "Z" or UsdGeom.GetStageMetersPerUnit(stage) != 1):
            raise ValueError(f"Expected a Z-up, meter-scale USD with a default prim: {self.path}")
        return stage


@dataclass(frozen=True)
class Pose:
    position: np.ndarray
    rotation: Rotation

    @classmethod
    def at(cls, position, yaw_deg=0.):
        return cls(np.asarray(position, dtype=float), Rotation.from_euler("z", yaw_deg, degrees=True))

    def apply(self, points):
        return self.rotation.apply(points) + self.position

    def translated(self, position):
        return Pose(np.asarray(position, dtype=float), self.rotation)

    def turned(self, pivot, axis, radians):
        delta = Rotation.from_rotvec(np.asarray(axis) * radians)
        return Pose(pivot + delta.apply(self.position - pivot), delta * self.rotation)


LIQUIDS = {
    "scoop_soup": Liquid("rice_soup", 0.18, (0.88, 0.76, 0.54),
                         0.083, 0.073, tuple(Pose.at(RICE_POSITION, COOKER_YAW_DEG).apply([.0002, -.0003, .103])), .005),
    "pour_tea": Liquid("water", 0.03, (0.63, 0.80, 0.87),
                       0.061, 0.040, tuple(Pose.at(KETTLE_POSITION, KETTLE_YAW_DEG).apply((*KETTLE_CENTER, .034))),
                       0.0035),
}


def scene_assets(task):
    if task == "scoop_soup":
        return {
            "cooker": Asset(SOUP_ASSETS / "rice_cooker/simready_usd/D00189.usd", RICE_POSITION, COOKER_YAW_DEG),
            "bowl": Asset(SOUP_ASSETS / "soup_bowl/simready_usd/D00296.usd", BOWL_POSITION, scale=BOWL_SCALE),
            "ladle": Asset(SOUP_ASSETS / "soup_ladle/simready_usd/D00485.usd", LADLE_POSITION, LADLE_YAW_DEG),
        }
    if task == "pour_tea":
        return {
            "kettle": Asset(TEA_ASSETS / "TeaPot/simready_usd/D00572.usd", KETTLE_POSITION, KETTLE_YAW_DEG),
            "cup": Asset(TEA_ASSETS / "TeaCup/simready_usd/D00855.usd", CUP_POSITION, CUP_YAW_DEG),
        }
    raise ValueError(f"Unknown liquid scene: {task}")


def source_mesh(stage, relative_path):
    """Extract a source mesh in asset coordinates, preserving its concavities."""
    path = stage.GetDefaultPrim().GetPath().AppendPath(relative_path)
    prim = stage.GetPrimAtPath(path)
    mesh = UsdGeom.Mesh(prim)
    transform = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(prim)).T
    points = np.asarray(mesh.GetPointsAttr().Get()) @ transform[:3, :3].T + transform[:3, 3]
    indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
    faces = []
    offset = 0
    for count in mesh.GetFaceVertexCountsAttr().Get():
        faces.extend((indices[offset], indices[offset + i], indices[offset + i + 1])
                     for i in range(1, count - 1))
        offset += count
    result = trimesh.Trimesh(points, faces)
    result.update_faces(result.nondegenerate_faces() & result.unique_faces())
    result.remove_unreferenced_vertices()
    result.fix_normals()
    return result


def cooker_hinge(stage):
    path = stage.GetDefaultPrim().GetPath().AppendPath("Joints/lid_hinge")
    joint = UsdPhysics.RevoluteJoint(stage.GetPrimAtPath(path))
    cache = UsdGeom.XformCache()
    body = stage.GetPrimAtPath(joint.GetBody0Rel().GetTargets()[0])
    transform = cache.GetLocalToWorldTransform(body)
    pivot = transform.Transform(Gf.Vec3d(joint.GetLocalPos0Attr().Get()))
    axis = np.eye(3)["XYZ".index(joint.GetAxisAttr().Get())]
    axis = np.asarray(transform.TransformDir(Gf.Vec3d(*axis)))
    return np.asarray(pivot), axis / np.linalg.norm(axis), joint.GetLowerLimitAttr().Get()


def _lathe(profile, center, sections=48):
    mesh = trimesh.creation.revolve(profile, sections=sections)
    mesh.apply_translation((*center, 0))
    mesh.fix_normals()
    return mesh


def _spout_solid(sections, *, cut_lip=False, sides=32):
    """Close measured horizontal sections into a solid for the shell Boolean."""
    z, x, rx, ry = sections.T
    center = np.column_stack((x, np.zeros(len(x)), z))
    angle = np.arange(sides) * (2 * np.pi / sides)
    rings = np.repeat(center[:, None, :], sides, axis=1)
    rings[:, :, 0] += rx[:, None] * np.cos(angle)
    rings[:, :, 1] += ry[:, None] * np.sin(angle)
    if cut_lip:
        rings[-1, :, 2] += KETTLE_LIP_SLOPE * (rings[-1, :, 0] - KETTLE_OUTLET[0])
    points = np.vstack((rings.reshape(-1, 3), center[[0, -1]]))
    faces = []
    for ring in range(len(center) - 1):
        for index in range(sides):
            a = ring * sides + index
            b = ring * sides + (index + 1) % sides
            faces.extend(((a, b, a + sides), (b, b + sides, a + sides)))
    last = (len(center) - 1) * sides
    for index in range(sides):
        next_index = (index + 1) % sides
        faces.extend(((len(points) - 2, next_index, index),
                      (len(points) - 1, last + index, last + next_index)))
    mesh = trimesh.Trimesh(points, faces)
    mesh.fix_normals()
    return mesh


def kettle_shell():
    """Fit a hollow collision shell to D00572 with an open, connected spout."""
    outer_radii = [(0, 0), (.040, 0), (.058, .003), (.068, .010), (.075, .020),
                   (.082, .035), (.084, .05), (.083, .065), (.077, .085),
                   (.070, .100), (.061, .115), (.051, .130), (.046, .141), (0, .141)]
    inner_radii = [(0, .004), *KETTLE_CAVITY[:, ::-1].tolist(), (0, .135)]
    outer = trimesh.boolean.union([_lathe(outer_radii, KETTLE_CENTER), _spout_solid(SPOUT_WALL, cut_lip=True)],
                                  engine="manifold")
    cavity = trimesh.boolean.union([_lathe(inner_radii, KETTLE_CENTER), _spout_solid(SPOUT_LUMEN)],
                                   engine="manifold")
    return trimesh.boolean.difference([outer, cavity], engine="manifold")


def cup_shell():
    """Fit the cup's measured floor and inner/outer radial profiles."""
    return _lathe([(0, 0), (.0268, 0), (.030, .010), (.035, .020), (.039, .035),
                   (.041, .050), (.040, .0548), (.0375, .0548), (.0377, .050),
                   (.0353, .035), (.030, .020), (.024, .010), (.020, .0078),
                   (0, .0078)], (-.004, -.0002))


def spout_lip_distance(points):
    """Signed height above the measured outlet plane in kettle coordinates."""
    return points[:, 2] - KETTLE_OUTLET[2] - KETTLE_LIP_SLOPE * (points[:, 0] - KETTLE_OUTLET[0])


def spout_profile(heights):
    z, x, rx, ry = SPOUT_LUMEN.T
    return np.interp(heights, z, x), np.interp(heights, z, rx), np.interp(heights, z, ry)


def scene_boundaries(task):
    """Return fixed and moving liquid collision meshes in each asset's coordinates."""
    assets = scene_assets(task)
    if task == "scoop_soup":
        cooker = assets["cooker"].open()
        cooker_pose = assets["cooker"].pose()
        bowl = source_mesh(assets["bowl"].open(), "part_00/mesh_node")
        bowl = bowl.simplify_quadric_decimation(face_count=4000)
        bowl.apply_scale(assets["bowl"].scale)
        fixed = {
            "pot": (source_mesh(cooker, "part_02/mesh_inner_pot"), cooker_pose),
            "bowl": (bowl, assets["bowl"].pose()),
        }
        moving = {
            "lid": (source_mesh(cooker, "part_04/mesh_cooker_lid"), cooker_pose),
            "ladle": (source_mesh(assets["ladle"].open(), "part_00/model"), assets["ladle"].pose()),
        }
        return fixed, moving
    return {"cup": (cup_shell(), assets["cup"].pose())}, {
        "kettle": (kettle_shell(), assets["kettle"].pose()),
    }


def initial_particles(liquid):
    horizontal = np.arange(-liquid.radius, liquid.radius + liquid.spacing / 2, liquid.spacing)
    layer_count = int(liquid.depth / liquid.spacing)
    vertical = (np.arange(layer_count) - (layer_count - 1) / 2) * liquid.spacing
    lattice = np.stack(np.meshgrid(horizontal, horizontal, vertical, indexing="ij"), axis=-1).reshape(-1, 3)
    inside = np.linalg.norm(lattice[:, :2], axis=1) <= liquid.radius
    return (lattice[inside] + liquid.center).astype(np.float32)


@wp.kernel
def _limit_velocity(velocity: wp.array[wp.vec3], limit: float):
    i = wp.tid()
    speed = wp.length(velocity[i])
    if speed > limit:
        velocity[i] *= limit / speed


@wp.func
def _sample_section(sections: wp.array[wp.vec4], height: float):
    section = sections[0]
    for i in range(1, sections.shape[0]):
        upper = sections[i]
        u = wp.clamp((height - section[0]) / (upper[0] - section[0]), 0., 1.)
        if height <= upper[0]:
            return wp.lerp(section, upper, u)
        section = upper
    return section


@wp.func
def _ellipse_projection(point: wp.vec3, center_x: float, center_y: float, rx: float, ry: float):
    dx = point[0] - center_x
    dy = point[1] - center_y
    scale = 1. / wp.max(1., wp.length(wp.vec2(dx / rx, dy / ry)))
    return wp.vec3(center_x + dx * scale, center_y + dy * scale, point[2])


@wp.func
def _interpolated_pose(before: wp.transform, after: wp.transform, fraction: float):
    return wp.transform(
        wp.lerp(wp.transform_get_translation(before), wp.transform_get_translation(after), fraction),
        wp.quat_slerp(wp.transform_get_rotation(before), wp.transform_get_rotation(after), fraction),
    )


@wp.kernel
def _contain_kettle(q: wp.array[wp.vec3], velocity: wp.array[wp.vec3], previous_local: wp.array[wp.vec3],
                    discharged: wp.array[int], body_sections: wp.array[wp.vec4], spout_sections: wp.array[wp.vec4],
                    before: wp.transform, after: wp.transform, start: float, end: float, dt: float,
                    outlet: wp.vec3, body_center: wp.vec2, slope: float):
    """Resolve swept escape through the thin wall in the moving kettle frame."""
    i = wp.tid()
    if discharged[i] != 0:
        return
    current = _interpolated_pose(before, after, end)
    p = wp.transform_point(wp.transform_inverse(current), q[i])
    previous = previous_local[i]
    lip = p[2] - outlet[2] - slope * (p[0] - outlet[0])
    old_lip = previous[2] - outlet[2] - slope * (previous[0] - outlet[0])
    if lip > 1.e-5 and old_lip <= 1.e-5:
        cross = wp.lerp(previous, p, wp.clamp(-old_lip / (lip - old_lip), 0., 1.))
        aperture = _sample_section(spout_sections, cross[2])
        hole = wp.vec2((cross[0] - outlet[0]) / aperture[2], cross[1] / aperture[3])
        if wp.length(hole) <= 1.:
            discharged[i] = 1
            return

    body_z = wp.clamp(p[2], .004, .135)
    body = _sample_section(body_sections, body_z)
    inside_body = _ellipse_projection(wp.vec3(p[0], p[1], body_z),
                                      body_center[0], body_center[1], body[1], body[1])
    spout_z = wp.clamp(p[2], .053, outlet[2] + slope * (p[0] - outlet[0]))
    tube = _sample_section(spout_sections, spout_z)
    inside_spout = _ellipse_projection(wp.vec3(p[0], p[1], spout_z), tube[1], 0., tube[2], tube[3])
    inside_spout[2] = wp.min(inside_spout[2], outlet[2] + slope * (inside_spout[0] - outlet[0]))

    corrected = inside_body
    if wp.length_sq(inside_spout - p) < wp.length_sq(inside_body - p):
        corrected = inside_spout
    correction = p - corrected
    if wp.length_sq(correction) > 1.e-12:
        previous_pose = _interpolated_pose(before, after, start)
        corrected_world = wp.transform_point(current, corrected)
        wall_velocity = (corrected_world - wp.transform_point(previous_pose, corrected)) / dt
        normal = wp.normalize(wp.transform_vector(current, correction))
        velocity[i] -= normal * wp.max(0., wp.dot(velocity[i] - wall_velocity, normal))
        q[i] = corrected_world
    previous_local[i] = corrected


class ServiceFluid(ExtractionFluid):
    """Drive the coffee fluid's triangle boundary from tabletop object poses."""

    def __init__(self, fixed, moving, liquid, *, dt, device):
        vertices, faces = [], []
        self.moving = moving
        offset = 0
        for name, (mesh, pose) in (*moving.items(), *fixed.items()):
            if not mesh.is_volume:
                raise ValueError(f"{name} collision mesh must be closed and outward wound")
            vertices.append(pose.apply(mesh.vertices))
            faces.append(mesh.faces + offset)
            offset += len(mesh.vertices)
        moving_count = sum(len(mesh.vertices) for mesh, _ in moving.values())
        particles = initial_particles(liquid)
        vertices = np.vstack(vertices).astype(np.float32)
        super().__init__(vertices, np.vstack(faces), particle_count=len(particles),
                         spacing=liquid.spacing, viscosity=liquid.viscosity,
                         dt=dt, iterations=3, device=device)
        self.plane_z = 0.
        self.emission_count = 0
        self.q.assign(particles)
        self.active.fill_(1)
        self.moving_points = self.mesh.points[:moving_count]
        self.wall_before = wp.clone(self.moving_points)
        self.wall_after = wp.clone(self.moving_points)
        self.wall_tick = wp.zeros(1, dtype=int, device=self.device)
        self.wall_steps = wp.zeros(1, dtype=int, device=self.device)
        self.kettle_pose = None
        if "kettle" in moving:
            self.kettle_pose = moving["kettle"][1]
            local = self.kettle_pose.rotation.inv().apply(particles - self.kettle_pose.position)
            self.kettle_local = wp.array(local.astype(np.float32), dtype=wp.vec3, device=self.device)
            self.discharged = wp.zeros(self.count, dtype=int, device=self.device)
            main = np.pad(KETTLE_CAVITY, ((0, 0), (0, 2)))
            self.body_sections = wp.array(main.astype(np.float32), dtype=wp.vec4, device=self.device)
            self.spout_sections = wp.array(SPOUT_LUMEN.astype(np.float32), dtype=wp.vec4, device=self.device)

    @staticmethod
    def _warp_pose(pose):
        return wp.transform(wp.vec3(*pose.position.tolist()), wp.quat(*pose.rotation.as_quat().tolist()))

    def advance_to(self, poses, steps, walls_move):
        if walls_move:
            vertices = np.vstack([poses[name].apply(mesh.vertices)
                                  for name, (mesh, _) in self.moving.items()])
            wp.copy(self.wall_before, self.moving_points)
            self.wall_after.assign(vertices.astype(np.float32))
            self.wall_steps.fill_(steps)
        if self.kettle_pose is not None:
            target = poses["kettle"] if walls_move else self.kettle_pose
            before, after = self._warp_pose(self.kettle_pose), self._warp_pose(target)
        for step in range(steps):
            if walls_move:
                self.wall_tick.fill_(step)
                wp.launch(_surface_motion, len(self.moving_points), inputs=[
                    self.wall_before, self.wall_after, self.moving_points,
                    self.wall_tick, self.wall_steps], device=self.device)
                self.mesh.refit()
            self.step()
            if self.kettle_pose is not None:
                wp.launch(_contain_kettle, self.count, inputs=[
                    self.q, self.velocity, self.kettle_local, self.discharged,
                    self.body_sections, self.spout_sections, before, after,
                    step / steps, (step + 1) / steps, self.dt,
                    wp.vec3(*KETTLE_OUTLET.tolist()), wp.vec2(*KETTLE_CENTER), KETTLE_LIP_SLOPE,
                ], device=self.device)
            # A thin moving wall can produce a large position projection in
            # one step. Keep that correction from becoming a ballistic launch.
            wp.launch(_limit_velocity, self.count, inputs=[self.velocity, 3.0], device=self.device)
        if self.kettle_pose is not None:
            self.kettle_pose = target
