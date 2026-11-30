"""Actor physical properties and Newton rigid/soft solver configuration."""

from dataclasses import dataclass, field
from fnmatch import fnmatch
import numpy as np


@dataclass
class ContactMaterialCfg:
    friction: float | None = None
    stiffness: float | None = None
    damping: float | None = None
    force_space: bool = False
    contact_dimension: int | None = None
    # MuJoCo torsional friction length: friction coefficient times effective patch radius.
    torsional_friction_radius_m: float | None = None
    rolling_friction_radius_m: float | None = None
    priority: int | None = None


@dataclass
class JointPhysicsCfg:
    friction: float = 0.0
    passive: bool = False
    stable_friction: bool = False


@dataclass
class ActorPhysicsCfg:
    """Paths are glob patterns against Newton's full USD labels."""

    path: str = "*"
    material: ContactMaterialCfg | None = None
    mass_kg: dict[str, float] = field(default_factory=dict)
    joints: dict[str, JointPhysicsCfg] = field(default_factory=dict)

    @classmethod
    def from_json(cls, path, selector):
        import json
        from pathlib import Path

        data = json.loads(Path(path).read_text())
        data = data.get("physics", data)
        return cls(
            path=selector,
            material=ContactMaterialCfg(**data.get("material", {})),
            mass_kg=data.get("mass_kg", {}),
            joints={
                name: JointPhysicsCfg(**cfg)
                for name, cfg in data.get("joints", {}).items()
            },
        )

    def apply_builder(self, builder):
        import warp as wp

        for i, name in enumerate(builder.body_label):
            if not fnmatch(name, self.path):
                continue
            for body, mass in self.mass_kg.items():
                if not fnmatch(name.rsplit("/", 1)[-1], body):
                    continue
                if not np.isfinite(mass) or mass <= 0 or builder.body_mass[i] <= 0:
                    raise ValueError(f"Invalid mass override for {name}")
                scale = mass / builder.body_mass[i]
                builder.body_mass[i] *= scale
                builder.body_inv_mass[i] /= scale
                builder.body_inertia[i] = wp.mat33(
                    *(np.asarray(builder.body_inertia[i]).ravel() * scale).tolist()
                )
                builder.body_inv_inertia[i] = wp.mat33(
                    *(np.asarray(builder.body_inv_inertia[i]).ravel() / scale).tolist()
                )
        if self.material:
            for attr, value in [
                ("mu", self.material.friction),
                ("ke", self.material.stiffness),
                ("kd", self.material.damping),
                ("mu_torsional", self.material.torsional_friction_radius_m),
                ("mu_rolling", self.material.rolling_friction_radius_m),
            ]:
                if value is None:
                    continue
                if not np.isfinite(value) or value < 0:
                    raise ValueError(f"Invalid contact {attr}")
                values = getattr(builder, "shape_material_" + attr)
                for i, name in enumerate(builder.shape_label):
                    if fnmatch(name, self.path):
                        values[i] = value
        if self.material and self.material.contact_dimension is not None:
            dimension = self.material.contact_dimension
            if type(dimension) is not int or dimension not in (1, 3, 4, 6):
                raise ValueError("Contact dimension must be 1, 3, 4, or 6")
            attribute = builder.custom_attributes["mujoco:condim"]
            if attribute.values is None:
                attribute.values = {}
            for i, name in enumerate(builder.shape_label):
                if fnmatch(name, self.path):
                    attribute.values[i] = dimension
        if self.material and self.material.priority is not None:
            priority = self.material.priority
            if type(priority) is not int or priority < 0:
                raise ValueError("Contact priority must be a nonnegative integer")
            attribute = builder.custom_attributes["mujoco:geom_priority"]
            if attribute.values is None:
                attribute.values = {}
            for i, name in enumerate(builder.shape_label):
                if fnmatch(name, self.path):
                    attribute.values[i] = priority
        for i, name in enumerate(builder.joint_label):
            if not fnmatch(name, self.path):
                continue
            cfg = self.joints.get(name.rsplit("/", 1)[-1])
            if cfg is None:
                continue
            if not np.isfinite(cfg.friction) or cfg.friction < 0:
                raise ValueError("Invalid joint friction")
            dof = builder.joint_qd_start[i]
            builder.joint_friction[dof] = cfg.friction
            if cfg.stable_friction and cfg.friction > 0:
                for key, values in [
                    ("solreffriction", (0.004, 1.0)),
                    ("solimpfriction", (0.9999, 0.9999, 0.001, 0.5, 2.0)),
                ]:
                    attribute = builder.custom_attributes["mujoco:" + key]
                    if attribute.values is None:
                        attribute.values = {}
                    attribute.values[dof] = attribute.dtype(*values)

    def apply_model(self, model):
        if self.material and self.material.force_space:
            from newton._src.solvers.mujoco.constants import SOLREF_MODE_FORCE_SPACE

            modes = model.mujoco.solref_mode.numpy()
            for i, name in enumerate(model.shape_label):
                if fnmatch(name, self.path):
                    modes[i] = SOLREF_MODE_FORCE_SPACE
            model.mujoco.solref_mode.assign(modes)
        for i, name in enumerate(model.joint_label):
            cfg = (
                self.joints.get(name.rsplit("/", 1)[-1])
                if fnmatch(name, self.path)
                else None
            )
            if cfg and cfg.passive:
                dof = int(model.joint_qd_start.numpy()[i])
                if (
                    int(model.joint_target_mode.numpy()[dof]) != 0
                    or float(model.joint_target_ke.numpy()[dof]) != 0
                    or float(model.joint_target_kd.numpy()[dof]) != 0
                ):
                    raise RuntimeError(f"Expected an undriven passive joint: {name}")


@dataclass
class NewtonEnvironmentCfg:
    substeps: int = 8
    contact_gap: float = 0.0001

    def apply(self, sim):
        from isaaclab_newton.physics import NewtonCfg, MJWarpSolverCfg

        if not isinstance(sim.physics, NewtonCfg):
            raise ValueError("Newton environment settings require Newton physics")
        sim.physics.num_substeps = self.substeps
        sim.physics.default_shape_cfg.gap = self.contact_gap
        if isinstance(sim.physics.solver_cfg, MJWarpSolverCfg):
            sim.physics.solver_cfg.integrator = "implicitfast"
            sim.physics.solver_cfg.use_mujoco_contacts = False


from newton.solvers import SolverMuJoCo, SolverVBD
from newton.solvers.experimental.coupled import SolverCoupledProxy
from isaaclab.utils import configclass
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonManager


class NewtonCoupledSoftBodyManager(NewtonManager):
    _builder_attribute_solvers = (SolverMuJoCo, SolverVBD)

    @classmethod
    def _prepare_builder_for_finalize(cls, builder):
        builder.color(balance_colors=False)

    @classmethod
    def _build_solver(cls, model, solver_cfg):
        import newton

        cls._substep_graph_batch=solver_cfg.vbd_substep_graph_batch
        cls._substep_graph=None
        rigid_kwargs = cls._filter_solver_kwargs(SolverMuJoCo, solver_cfg)
        rigid_kwargs.pop("ls_parallel", None)
        rigid_kwargs["use_mujoco_contacts"] = False
        bodies = list(range(model.body_count))
        model.soft_contact_ke = solver_cfg.soft_contact_ke
        model.soft_contact_kd = solver_cfg.soft_contact_kd
        model.soft_contact_mu = solver_cfg.soft_contact_mu
        particle_solver = SolverVBD
        if solver_cfg.vbd_force_audit:
            from ..skill_shell_solver import ShellContactAuditVBD
            particle_solver = ShellContactAuditVBD
        if solver_cfg.vbd_global_translation:
            from ..skill_shell_solver import ShellTranslationVBD
            particle_solver = ShellTranslationVBD
        NewtonManager._solver = SolverCoupledProxy(
            model=model,
            entries=[
                SolverCoupledProxy.Entry(
                    name="robot",
                    solver=lambda view: SolverMuJoCo(view, **rigid_kwargs),
                    bodies=bodies,
                    joints=list(range(model.joint_count)),
                ),
                SolverCoupledProxy.Entry(
                    name="soft",
                    solver=lambda view: particle_solver(
                        view,
                        iterations=solver_cfg.vbd_iterations,
                        **({"rigid_modes":solver_cfg.vbd_global_rigid_modes} if solver_cfg.vbd_global_translation else {}),
                        rigid_compliant_alm=True,
                        rigid_body_contact_buffer_size=solver_cfg.vbd_rigid_contact_capacity,
                        rigid_body_particle_contact_buffer_size=1024,
                        friction_epsilon=1e-4,
                        particle_enable_self_contact=solver_cfg.vbd_self_contact,
                        particle_self_contact_margin=.0006 if solver_cfg.vbd_self_contact else None,
                        particle_self_contact_gap=.0012 if solver_cfg.vbd_self_contact else None,
                    ),
                    bodies=[],
                    particles=list(range(model.particle_count)),
                ),
            ],
            coupling=SolverCoupledProxy.Config(
                proxies=[
                    SolverCoupledProxy.Proxy(
                        source="robot",
                        destination="soft",
                        bodies=bodies,
                        mode="staggered",
                        mass_scale=1.0,
                        collision_pipeline=lambda view: newton.CollisionPipeline(
                            view, soft_contact_gap=0.002,
                            enable_rigid_soft_full_surface_contact=solver_cfg.full_surface_contact
                        ),
                        collide_interval=1,
                    )
                ],
                iterations=1,
            ),
        )
        NewtonManager._use_single_state = False
        NewtonManager._needs_collision_pipeline = True
        NewtonManager._supports_rigid_body_force_input = True

    @classmethod
    def _invalidate_graph(cls):
        cls._substep_graph=None
        super()._invalidate_graph()

    @classmethod
    def _solver_specific_clear(cls):
        cls._substep_graph=None
        super()._solver_specific_clear()

    @classmethod
    def _run_solver_substeps(cls, contacts):
        """Bound graph memory without changing solver dt or the number of solves.

        Opt-in adapter for Newton's double-buffered manager. Even chunks leave
        both the manager and coupled solver buffers at their original parity.
        Actuators and force staging remain in the normal outer-frame path.
        """
        import warp as wp
        batch=cls._substep_graph_batch
        total=cls._num_substeps
        if not batch or not cls._solver.model.device.is_cuda:
            return super()._run_solver_substeps(contacts)
        if batch%2 or total%batch or batch%max(1,cls._collision_decimation):
            raise ValueError('VBD graph batch must be even and divide the substep count')
        def chunk():
            previous=NewtonManager._num_substeps
            NewtonManager._num_substeps=batch
            try:
                super(NewtonCoupledSoftBodyManager,cls)._run_solver_substeps(contacts)
            finally:
                NewtonManager._num_substeps=previous
            # A native full frame collides between substeps. Retain this
            # boundary collision between captured chunks as well.
            if cls._collision_decimation>0 and cls._needs_collision_pipeline and contacts is not None:
                cls._collision_pipeline.collide(cls.backend.state_0,contacts)
        remaining=total//batch
        if cls._substep_graph is None:
            chunk()  # one actual batch also warms lazy solver allocations
            with wp.ScopedCapture(device=cls._solver.model.device) as capture:
                chunk()
            cls._substep_graph=capture.graph
            remaining-=1
        for _ in range(remaining):
            wp.capture_launch(cls._substep_graph)


@configclass
class CoupledSoftBodyCfg(MJWarpSolverCfg):
    class_type: type = NewtonCoupledSoftBodyManager
    solver_type: str = "newton_mujoco_vbd_coupled"
    use_mujoco_contacts: bool = False
    integrator: str = "implicitfast"

    soft_contact_ke: float = 1500.0
    soft_contact_kd: float = 0.1
    soft_contact_mu: float = 0.68
    full_surface_contact: bool = False
    vbd_global_rigid_modes: bool = False
    vbd_force_audit: bool = False
    vbd_global_translation: bool = False
    vbd_iterations: int = 20
    vbd_self_contact: bool = False
    vbd_rigid_contact_capacity: int = 64
    vbd_substep_graph_batch: int = 0
