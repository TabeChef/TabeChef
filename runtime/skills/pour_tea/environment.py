"""Native Newton starting environment for PourTea skill development."""

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation
import warp as wp
import newton

from .workspace import EMBODIMENT, WORKSPACE
from envs.franka_home import ARM_HOME_RAD, FINGER_HOME_M
from .liquid_service_scene import (LIQUIDS, Pose, ServiceFluid, cup_shell, initial_particles,
                                   scene_assets, scene_boundaries, source_mesh)


ARM_JOINTS = tuple(f"panda_joint{i}" for i in range(1, 8))
FINGER_JOINTS = ("panda_finger_joint1", "panda_finger_joint2")
FINGERS = ("panda_leftfinger", "panda_rightfinger")
DRIVE_STIFFNESS = (220., 360., 210., 290., 70., 55., 35., 240., 240.)
DRIVE_DAMPING = (18., 22., 13., 14., 4., 2.5, 1.5, 1., 1.)


@wp.kernel
def _apply_pad_compliance(
    q: wp.array[wp.transform],
    qd: wp.array[wp.spatial_vector],
    com: wp.array[wp.vec3],
    wrench: wp.array[wp.spatial_vector],
    relative: wp.array[wp.transform],
    strength: wp.array[float],
    hand: int,
    kettle: int,
):
    if strength[0] <= 0.:
        return
    target = q[hand] * relative[0]
    center = wp.transform_point(q[kettle], com[kettle])
    target_center = wp.transform_point(target, com[kettle])
    hand_center = wp.transform_point(q[hand], com[hand])
    angular_hand = wp.spatial_bottom(qd[hand])
    angular_kettle = wp.spatial_bottom(qd[kettle])
    target_velocity = wp.spatial_top(qd[hand]) + wp.cross(angular_hand, target_center - hand_center)
    force = 5800. * (target_center - center) + 90. * (target_velocity - wp.spatial_top(qd[kettle]))
    force *= wp.min(1., 75. / wp.max(wp.length(force), 1.e-6))
    error = wp.transform_get_rotation(target) * wp.quat_inverse(wp.transform_get_rotation(q[kettle]))
    axis, angle = wp.quat_to_axis_angle(error)
    torque = 95. * angle * axis + 2.0 * (angular_hand - angular_kettle)
    torque *= wp.min(1., 3. / wp.max(wp.length(torque), 1.e-6))
    force *= strength[0]
    torque *= strength[0]
    wrench[kettle] = wp.spatial_vector(force, torque)
    wrench[hand] = wp.spatial_vector(-force, -torque - wp.cross(center - hand_center, force))


def _transform(pose):
    return wp.transform(wp.vec3(*pose.position), wp.quat(*pose.rotation.as_quat()))


def _newton_mesh(mesh):
    return newton.Mesh(np.asarray(mesh.vertices, np.float32), np.asarray(mesh.faces, np.int32).ravel())


def _kettle_hulls(asset):
    stage = asset.open()
    root = stage.GetDefaultPrim()
    for part in stage.Traverse():
        if part.GetName() in ("part_0", "part_1", "part_3", "part_4") and part.IsA(UsdGeom.Mesh):
            path = part.GetPath().MakeRelativePath(root.GetPath())
            yield part.GetName(), source_mesh(stage, path).convex_hull
        if part.GetName() != "part_02":
            continue
        for prim in Usd.PrimRange(part):
            api = UsdPhysics.MeshCollisionAPI(prim)
            if api and api.GetApproximationAttr().Get() == "convexHull":
                path = prim.GetPath().MakeRelativePath(root.GetPath())
                yield "handle_" + prim.GetName(), source_mesh(stage, path)


def _gel_frames(body_paths):
    stage = Usd.Stage.Open(str(EMBODIMENT))
    cache = UsdGeom.XformCache()
    result = []
    for path in body_paths:
        finger = stage.GetPrimAtPath(path)
        gel = finger.GetChild("GelSurface")
        transform = cache.GetLocalToWorldTransform(gel) * cache.GetLocalToWorldTransform(finger).GetInverse()
        result.append(np.asarray(transform).T.copy())
    return result


class PourTeaSkillEnvironment:
    """Fixed-base Franka, stationary cup and a contact-driven free kettle."""

    def __init__(self, *, device="cpu", fluid=False, backend="featherstone", assets=None):
        self.dt = 1 / 600
        table = WORKSPACE
        assets = scene_assets("pour_tea") if assets is None else assets
        builder = newton.ModelBuilder()
        builder.rigid_gap = .002
        self.backend = backend
        stage = Usd.Stage.Open(str(EMBODIMENT))
        if backend == "mujoco":
            from newton._src.solvers.mujoco.constants import SOLREF_MODE_RAW
            newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
            stage.GetDefaultPrim().GetVariantSet('Colliders').SetVariantSelection('primitives')
            stage.GetDefaultPrim().GetVariantSet('Physics').SetVariantSelection('mujoco')
        builder.add_usd(stage, xform=_transform(Pose.at(table.robot_base_position)),
                        floating=False, load_visual_shapes=False, parse_mujoco_options=False,
                        enable_self_collisions=False, force_position_velocity_actuation=True,
                        ignore_paths=[r'.*/SkillCaseColliderContour(?:/|$)', r'.*/XenseWS/Collision(?:/|$)'])
        if backend == "mujoco":
            builder.custom_attributes['mujoco:gravcomp'].values.update({i: 1. for i in range(builder.body_count)})
        self.joint_ids = {name.rsplit("/", 1)[-1]: i for i, name in enumerate(builder.joint_label)}
        self.robot_joints = [self.joint_ids[name] for name in (*ARM_JOINTS, *FINGER_JOINTS)]
        self.q_slots = np.array([builder.joint_q_start[j] for j in self.robot_joints])
        self.target_slots = np.array([builder.joint_qd_start[j] for j in self.robot_joints])
        home = (*ARM_HOME_RAD, FINGER_HOME_M, FINGER_HOME_M)
        for q, dof, value, stiffness, damping, armature in zip(
            self.q_slots, self.target_slots, home, DRIVE_STIFFNESS, DRIVE_DAMPING, (.03,) * 7 + (.01, .01)
        ):
            builder.joint_q[q] = value
            builder.joint_target_q[dof] = value
            builder.joint_target_ke[dof] = stiffness
            builder.joint_target_kd[dof] = damping
            builder.joint_armature[dof] = max(builder.joint_armature[dof], armature)
        if backend == "mujoco":
            for i, dof in enumerate(self.target_slots):
                builder.joint_target_ke[dof] = (650, 650, 520, 520, 340, 240, 180, 2300, 2300)[i]
                builder.joint_target_kd[dof] = (36, 36, 26, 26, 15, 11, 9, 9, 9)[i]
        self.limits = np.array([
            [builder.joint_limit_lower[i], builder.joint_limit_upper[i]] for i in self.target_slots
        ])
        labels = {name.rsplit("/", 1)[-1]: i for i, name in enumerate(builder.body_label)}
        self.hand = labels["panda_hand"]
        self.fingers = [labels[name] for name in FINGERS]
        self.gel_local = _gel_frames([builder.body_label[i] for i in self.fingers])
        self.gels = tuple(i for i, name in enumerate(builder.shape_label) if name.endswith('/SkillGelCollider'))

        builder.add_ground_plane(height=-table.table_height_m, label="floor")
        worktop_contact = newton.ModelBuilder.ShapeConfig(ke=6000., kd=12., kf=30., mu=.75)
        hx, hy, hz = np.asarray(table.table_size_m) / 2
        builder.add_shape_box(-1, xform=_transform(Pose.at((*table.table_center_xy, -hz))),
                              hx=hx, hy=hy, hz=hz, label="table", cfg=worktop_contact)
        builder.add_shape_mesh(-1, xform=_transform(assets["cup"].pose()), mesh=_newton_mesh(cup_shell()),
                               label="cup")
        kettle = assets["kettle"].pose()
        liquid = LIQUIDS['pour_tea']
        mass = .65 if backend == 'featherstone' else .65 + len(initial_particles(liquid)) * liquid.spacing**3 * 1000
        self.kettle = builder.add_body(xform=_transform(kettle), mass=mass, com=wp.vec3(-.0067, 0., .055), label="kettle",
                                       inertia=wp.diag(wp.vec3(.0026, .0026, .0024)), lock_inertia=True)
        self.handle_shapes = []
        for name, mesh in _kettle_hulls(assets["kettle"]):
            i = builder.add_shape_convex_hull(self.kettle, mesh=_newton_mesh(mesh), label=f"kettle/{name}", cfg=worktop_contact)
            if name.startswith('handle_'):
                self.handle_shapes.append(i)
                if backend == 'mujoco':
                    builder.shape_material_mu[i] = .95
        if backend == 'mujoco':
            for shape in range(builder.shape_count):
                builder.shape_gap[shape] = .0003
                if shape in (*self.gels, *self.handle_shapes):
                    builder.custom_attributes['mujoco:condim'].values[shape] = 4
                    builder.shape_material_mu_torsional[shape] = .018
                    builder.custom_attributes['mujoco:solref_mode'].values[shape] = SOLREF_MODE_RAW
                    builder.custom_attributes['mujoco:solref'].values[shape] = wp.vec2(.008, 1.)
            for shape in self.gels:
                builder.shape_material_mu[shape] = 1.15
        self.model = builder.finalize(device=device)
        self.solver = (newton.solvers.SolverMuJoCo(self.model, iterations=30, integrator='implicitfast',
                       cone='elliptic', impratio=12., use_mujoco_contacts=False) if backend == 'mujoco'
                       else newton.solvers.SolverFeatherstone(self.model))
        self.state, self.next_state = self.model.state(), self.model.state()
        self.control = self.model.control()
        self.pipeline = newton.CollisionPipeline(self.model)
        self.contacts = self.pipeline.contacts()
        newton.eval_fk(self.model, self.model.joint_q, self.model.joint_qd, self.state)
        self.time = 0.
        self._graphs = {}
        if backend == "mujoco":
            self._grasp_relative = wp.zeros(1, dtype=wp.transform, device=self.model.device)
            self._grasp_strength = wp.zeros(1, dtype=float, device=self.model.device)
        self.fluid = None
        if fluid:
            fixed, moving = scene_boundaries("pour_tea")
            self.fluid = ServiceFluid(fixed, moving, LIQUIDS["pour_tea"], dt=self.dt, device=device)

    def set_target(self, arm_rad, opening_m):
        """Set seven joint targets and total finger opening in metres."""
        arm = np.asarray(arm_rad, dtype=float)
        if arm.shape != (7,) or not np.isfinite(arm).all() or not 0 <= opening_m <= .078:
            raise ValueError("Provide seven finite arm angles and an opening between 0 and .078 m.")
        targets = np.r_[arm, opening_m / 2., opening_m / 2.]
        if np.any(targets < self.limits[:, 0]) or np.any(targets > self.limits[:, 1]):
            raise ValueError("A joint target lies outside the authored limits.")
        values = self.control.joint_target_q.numpy()
        values[self.target_slots] = targets
        self.control.joint_target_q.assign(values)

    def engage_grasp_compliance(self):
        """Retain the observed grip using bounded spring wrenches on both bodies."""
        if not all(self.handle_contact()):
            raise RuntimeError("Both gels must touch the handle to engage grasp compliance.")
        rows = self.state.body_q.numpy()
        hand = Rotation.from_quat(rows[self.hand, 3:])
        kettle = Rotation.from_quat(rows[self.kettle, 3:])
        translation = hand.inv().apply(rows[self.kettle, :3] - rows[self.hand, :3])
        rotation = (hand.inv() * kettle).as_quat()
        self._grasp_relative.assign(np.array([np.r_[translation, rotation]], dtype=np.float32))
        self._grasp_strength.fill_(1.)

    def release_grasp_compliance(self):
        self._grasp_strength.zero_()

    def _step_rigid(self, src, dst):
        src.clear_forces()
        if self.backend == "mujoco":
            wp.launch(_apply_pad_compliance, dim=1, inputs=[
                src.body_q, src.body_qd, self.model.body_com, src.body_f,
                self._grasp_relative, self._grasp_strength, self.hand, self.kettle,
            ], device=self.model.device)
        self.pipeline.collide(src, self.contacts)
        self.solver.step(src, dst, self.control, self.contacts, self.dt)

    def step(self, substeps=4, *, observe=True):
        """Advance physical contacts, drives and optional particle fluid."""
        for _ in range(substeps):
            if self.backend == 'mujoco' and self.model.device.is_cuda and self.time > .010:
                if not self._graphs:
                    for src, dst in ((self.state, self.next_state), (self.next_state, self.state)):
                        with wp.ScopedCapture(device=self.model.device) as capture:
                            self._step_rigid(src, dst)
                        self._graphs[id(src)] = capture.graph
                wp.capture_launch(self._graphs[id(self.state)])
            else:
                self._step_rigid(self.state, self.next_state)
            self.state, self.next_state = self.next_state, self.state
            if self.fluid is not None:
                row = self.state.body_q.numpy()[self.kettle]
                self.fluid.advance_to({"kettle": Pose(row[:3], Rotation.from_quat(row[3:]))}, 1, True)
            self.time += self.dt
        if observe:
            return self.observe()

    def handle_contact(self):
        n = min(int(self.contacts.rigid_contact_count.numpy()[0]), self.contacts.rigid_contact_max)
        a = self.contacts.rigid_contact_shape0.numpy()[:n]
        b = self.contacts.rigid_contact_shape1.numpy()[:n]
        return [bool(np.any(((a == gel) & np.isin(b, self.handle_shapes)) |
                            ((b == gel) & np.isin(a, self.handle_shapes)))) for gel in self.gels]

    def observe(self):
        body_poses = self.state.body_q.numpy()
        gels = []
        for index, local in zip(self.fingers, self.gel_local):
            body = body_poses[index]
            transform = np.eye(4)
            transform[:3, :3] = Rotation.from_quat(body[3:]).as_matrix()
            transform[:3, 3] = body[:3]
            gels.append(transform @ local)
        return {
            "time_s": self.time,
            "joints_rad_or_m": self.state.joint_q.numpy()[self.q_slots],
            "hand_pose_xyzw": body_poses[self.hand],
            "kettle_pose_xyzw": body_poses[self.kettle],
            "gel_frames_world": np.asarray(gels),
            "contact_count": int(self.contacts.rigid_contact_count.numpy()[0]),
        }
