"""Native Newton starting environment for PourTea skill development."""

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation
import warp as wp
import newton

from ..environment import environment_preset
from ..franka_home import ARM_HOME_RAD, FINGER_HOME_M
from ..liquid_service_scene import ASSETS, LIQUIDS, Pose, ServiceFluid, cup_shell, scene_assets, scene_boundaries, source_mesh


EMBODIMENT = ASSETS / "embodiments/franka/banana/franka_xensews_skill_active_surface.usda"
ARM_JOINTS = tuple(f"panda_joint{i}" for i in range(1, 8))
FINGER_JOINTS = ("panda_finger_joint1", "panda_finger_joint2")
FINGERS = ("panda_leftfinger", "panda_rightfinger")
DRIVE_STIFFNESS = (220., 360., 210., 290., 70., 55., 35., 240., 240.)
DRIVE_DAMPING = (18., 22., 13., 14., 4., 2.5, 1.5, 1., 1.)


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

    def __init__(self, *, device="cpu", fluid=False, arm_damping_scale=1.0):
        if not np.isfinite(arm_damping_scale) or arm_damping_scale <= 0:
            raise ValueError("Arm drive damping scale must be finite and positive.")
        self.arm_damping_scale = float(arm_damping_scale)
        arm_dofs = len(ARM_JOINTS)
        drive_damping = tuple(kd * self.arm_damping_scale for kd in DRIVE_DAMPING[:arm_dofs]) + DRIVE_DAMPING[arm_dofs:]
        self.dt = 1 / 600
        table = environment_preset("kitchen_refined")
        assets = scene_assets(self.scene_name)
        builder = newton.ModelBuilder()
        builder.rigid_gap = .002
        builder.add_usd(str(EMBODIMENT), xform=_transform(Pose.at(table.robot_base_position)),
                        floating=False, load_visual_shapes=False, parse_mujoco_options=False)
        self.joint_ids = {name.rsplit("/", 1)[-1]: i for i, name in enumerate(builder.joint_label)}
        self.robot_joints = [self.joint_ids[name] for name in (*ARM_JOINTS, *FINGER_JOINTS)]
        self.q_slots = np.array([builder.joint_q_start[j] for j in self.robot_joints])
        self.target_slots = np.array([builder.joint_qd_start[j] for j in self.robot_joints])
        home = (*ARM_HOME_RAD, FINGER_HOME_M, FINGER_HOME_M)
        for q, dof, value, stiffness, damping, armature in zip(
            self.q_slots, self.target_slots, home, DRIVE_STIFFNESS, drive_damping, (.03,) * 7 + (.01, .01)
        ):
            builder.joint_q[q] = value
            builder.joint_target_q[dof] = value
            builder.joint_target_ke[dof] = stiffness
            builder.joint_target_kd[dof] = damping
            builder.joint_armature[dof] = max(builder.joint_armature[dof], armature)
        self.limits = np.array([
            [builder.joint_limit_lower[i], builder.joint_limit_upper[i]] for i in self.target_slots
        ])
        labels = {name.rsplit("/", 1)[-1]: i for i, name in enumerate(builder.body_label)}
        self.hand = labels["panda_hand"]
        self.fingers = [labels[name] for name in FINGERS]
        self.gel_local = _gel_frames([builder.body_label[i] for i in self.fingers])

        builder.add_ground_plane(height=-table.table_height_m, label="floor")
        worktop_contact = newton.ModelBuilder.ShapeConfig(ke=6000., kd=12., kf=30., mu=.75)
        hx, hy, hz = np.asarray(table.table_size_m) / 2
        builder.add_shape_box(-1, xform=_transform(Pose.at((*table.table_center_xy, -hz))),
                              hx=hx, hy=hy, hz=hz, label="table", cfg=worktop_contact)
        self._add_objects(builder, assets, worktop_contact)
        self.model = builder.finalize(device=device)
        self.solver = newton.solvers.SolverFeatherstone(self.model)
        self.state, self.next_state = self.model.state(), self.model.state()
        self.control = self.model.control()
        self.pipeline = newton.CollisionPipeline(self.model)
        self.contacts = self.pipeline.contacts()
        newton.eval_fk(self.model, self.model.joint_q, self.model.joint_qd, self.state)
        self.time = 0.
        self.fluid = None
        if fluid:
            fixed, moving = scene_boundaries("pour_tea")
            self.fluid = ServiceFluid(fixed, moving, LIQUIDS["pour_tea"], dt=self.dt, device=device)

    scene_name = "pour_tea"
    object_name = "kettle"

    def _add_objects(self, builder, assets, contact):
        builder.add_shape_mesh(-1, xform=_transform(assets["cup"].pose()), mesh=_newton_mesh(cup_shell()), label="cup")
        kettle = assets["kettle"].pose()
        self.kettle = builder.add_body(xform=_transform(kettle), mass=.65, com=wp.vec3(-.0067, 0., .055), label="kettle",
                                       inertia=wp.diag(wp.vec3(.0026, .0026, .0024)), lock_inertia=True)
        for name, mesh in _kettle_hulls(assets["kettle"]):
            builder.add_shape_convex_hull(self.kettle, mesh=_newton_mesh(mesh), label=f"kettle/{name}", cfg=contact)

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

    def step(self, substeps=4):
        """Advance physical contacts, drives and optional particle fluid."""
        for _ in range(substeps):
            self.state.clear_forces()
            self.pipeline.collide(self.state, self.contacts)
            self.solver.step(self.state, self.next_state, self.control, self.contacts, self.dt)
            self.state, self.next_state = self.next_state, self.state
            if self.fluid is not None:
                row = self.state.body_q.numpy()[self.kettle]
                self.fluid.advance_to({"kettle": Pose(row[:3], Rotation.from_quat(row[3:]))}, 1, True)
            self.time += self.dt
        return self.observe()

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
            f"{self.object_name}_pose_xyzw": body_poses[getattr(self, self.object_name)],
            "gel_frames_world": np.asarray(gels),
            "contact_count": int(self.contacts.rigid_contact_count.numpy()[0]),
        }
