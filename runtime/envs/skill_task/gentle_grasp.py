"""Independent gentle_grasp scene and collection task."""

from pathlib import Path
import numpy as np
from isaaclab.utils import configclass
from .._base_task import BaseTask
from ..utils.collection import (
    GraspSceneCfg,
    GraspTaskCfg,
    TactileGraspMeasurements,
    collection_asset_path,
    sample_orientation_wxyz,
)
from isaaclab.assets import AssetBaseCfg
import isaaclab.sim as sim_utils
from ..utils.skill import gentle_grasp_goal as evaluate_goal, grasp, lift_hold

FORCE_GUARD_PHASES = frozenset(("close", "lift", "hold"))


def solver_force_exceedance(phase, normal_forces_n, limit_n):
    """Return the first pad that exceeds the provisional Newton force cap."""
    if phase not in FORCE_GUARD_PHASES:
        return None
    forces = np.asarray(normal_forces_n, dtype=float)
    if forces.shape != (2,) or not np.isfinite(forces).all():
        raise ValueError("Expected two finite Newton pad-normal force measurements")
    side = int(np.argmax(forces))
    if forces[side] <= limit_n:
        return None
    return dict(finger=side, force_n=float(forces[side]), limit_n=float(limit_n))


@configclass
class TaskCfg(GraspTaskCfg):
    skill: str = "gentle_grasp"
    object_asset: str = "G3_paper_cup"
    deformable: bool = True
    adapter_end_effector: bool = True
    force_audit: bool = False
    pose_mode: str | None = None
    scene: GraspSceneCfg = GraspSceneCfg(
        num_envs=1, env_spacing=2.0, replicate_physics=True
    )

    def __post_init__(self):
        self.configure_collection(pose_mode=self.pose_mode)
        if self.force_audit:
            self.sample_data.update(yaw_deg=0., material_stiffness_scale=1., dataset_role="force_audit")
            self.sample_data.pop("scene_fingerprint", None)
        super().__post_init__()
        entry = self.collection_config["objects"][self.object_asset]
        self.record_diagnostics = entry.get("record_diagnostics", self.record_diagnostics)
        folder = collection_asset_path(self.collection_config, self.object_asset)
        visual = entry.get("visual_entry", "runtime_shell.usda" if entry.get("shell") else "visual.usdc")
        rotation = (0., 0., 0., 1.)
        if self.object_asset == "G2_sponge":
            w, x, y, z = sample_orientation_wxyz(self.sample_data)
            rotation = (x, y, z, w)
        self.scene.sponge_visual = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/SpongeVisual",
            spawn=sim_utils.UsdFileCfg(usd_path=str(folder / visual)),
            init_state=AssetBaseCfg.InitialStateCfg(
                pos=tuple(self.sample_data["position_m"]), rot=rotation
            ),
        )
        if self.object_asset != "G2_sponge":
            self.scene.left_support = None
            solver = self.sim.physics.solver_cfg
            for key, value in entry.get("shell_physics", {}).items():
                setattr(solver, key, value)
        # Keep the finger housing clear of the floor, as in main clean_bowl.
        pedestal_height = entry.get("pedestal_height_m", .03 if self.object_asset == "G2_sponge" else 0.)
        if pedestal_height > 0:
            self.scene.left_support = AssetBaseCfg(
                prim_path="{ENV_REGEX_NS}/GraspPedestal",
                spawn=sim_utils.CuboidCfg(
                    size=(0.06, 0.035, pedestal_height),
                    collision_props=sim_utils.UsdPhysicsCollisionCfg(),
                    visual_material=sim_utils.PreviewSurfaceCfg(
                        diffuse_color=(0.2, 0.25, 0.3)
                    ),
                ),
                init_state=AssetBaseCfg.InitialStateCfg(
                    pos=(*self.sample_data["position_m"][:2], pedestal_height / 2),
                    rot=rotation,
                ),
            )
        self.robot.robot.spawn.usd_path = str(
            Path(__file__).resolve().parents[2]
            / entry.get("embodiment", (
                "assets/embodiments/franka/franka_xensews_adapter_soft.usda"
                if self.adapter_end_effector
                else "assets/embodiments/franka/franka_xensews_skill_soft.usda"
            ))
        )
        if entry.get("curobo_yaml"):
            self.robot.curobo_yaml = str(Path(__file__).resolve().parents[2] / entry["curobo_yaml"])


class Task(TactileGraspMeasurements, BaseTask):
    evaluate_goal = staticmethod(evaluate_goal)

    def _reset_actors(self):
        super()._reset_actors()
        if self.cfg.object_asset != "G3_paper_cup":
            return
        from isaaclab_newton.physics import NewtonManager

        if self.cfg.force_audit:
            self.skill_call.stop_on_unsafe = False
        coupled = NewtonManager._solver
        self._pad_mapping = next(m for m in coupled._proxy_mappings if m.src_name == "robot" and m.dst_name == "soft")
        labels = coupled.solver("soft").model.body_label
        ids = self._pad_mapping.destination_local_to_proxy_global.numpy()
        self._pad_proxy_ids = [int(ids[next(i for i, label in enumerate(labels)
                                         if label.endswith(f"/panda_{side}finger"))])
                               for side in ("left", "right")]
        if min(self._pad_proxy_ids) < 0:
            raise RuntimeError("Missing gentle-grasp finger proxy force mapping")
        self._force_limit = self.asset_spec["limits"]["normal_force_per_pad_n"]
        self._force_rows = []
        self._force_limit_exceedance = None

    def _on_step(self):
        super()._on_step()
        if hasattr(self, "_pad_proxy_ids"):
            reaction = self._pad_mapping.coupling_forces.numpy()[self._pad_proxy_ids, :3]
            force = np.abs(reaction @ self._robot_manager.get_ee_pose().R[:, 1])
            if not np.isfinite(force).all():
                raise RuntimeError("Nonfinite Newton finger proxy reaction")
            self._force_rows.append((self.step_count + 1, self.phase, *force.tolist()))
            exceedance = solver_force_exceedance(self.phase, force, self._force_limit)
            if not self.cfg.force_audit and exceedance is not None:
                if self._force_limit_exceedance is None:
                    self._force_limit_exceedance = dict(step=self.step_count + 1,
                        phase=self.phase, **exceedance)
                self.failures.add("normal_force_limit")

    def force_audit_summary(self):
        rows = self._force_rows
        checked_rows = [row for row in rows if row[1] in FORCE_GUARD_PHASES]
        peaks = [max(checked_rows, key=lambda row: row[2 + side]) for side in range(2)] if checked_rows else []
        first = [next((row for row in checked_rows if row[2 + side] > self._force_limit), None)
                 for side in range(2)]
        return dict(source="Newton VBD finger proxy reaction projected on the jaw closing axis",
                    sample_hz=1 / self.cfg.sim.dt, sample_count=len(rows), limit_n=self._force_limit,
                    peak_n=[row[2 + side] for side, row in enumerate(peaks)],
                    peak_step=[row[0] for row in peaks], peak_phase=[row[1] for row in peaks],
                    first_exceedance=[None if row is None else dict(step=row[0], phase=row[1], force_n=row[2 + side])
                                      for side, row in enumerate(first)],
                    enforced=not self.cfg.force_audit,
                    enforcement_phases=["close", "lift", "hold"],
                    exceedance=getattr(self, "_force_limit_exceedance", None))

    def _play_once(self):
        self.move(grasp(self), tag="grasp")
        self.finished = bool(self.move(lift_hold(self, tighten=False), tag="lift_hold"))
        return self.finished
