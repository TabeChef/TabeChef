"""Shared tactile task configuration, sampling, measurements and collection checks."""

from __future__ import annotations

import hashlib
import json
import math
import random

from isaaclab.utils import configclass
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab_newton.cloner import newton_builder_world_hook
from .._base_task import BaseTaskCfg, BaseSceneCfg
from ..actor.assets import asset_properties
from .paths import PROJECT_ROOT, ASSETS_ROOT
from .transforms import Pose
from .skill import SafetyConfig, SkillCall, wait
import numpy as np

SPLITS = ("train", "validation", "generalization")


def load_collection_config(skill):
    if skill not in ("blind_explore_grasp", "gentle_grasp", "stable_lift_hold"):
        raise ValueError(f"Task {skill!r} does not have a collection skill")
    return json.loads((PROJECT_ROOT / "task_config" / (skill + ".json")).read_text())


def collection_asset_path(config, asset):
    """Allow task-owned assets while retaining existing skill asset locations."""
    entry = config["objects"][asset]
    return PROJECT_ROOT / entry.get("asset_path", "assets/objects/skill_task/" + asset)


def sample_orientation_wxyz(sample):
    yaw = math.radians(sample["yaw_deg"])
    return (math.cos(yaw / 2), 0., 0., math.sin(yaw / 2))


def position_partition(x, y):
    """Hold out whole 2 mm XY cells; nearby resets cannot cross the ID split."""
    cell = (math.floor(x / 0.002), math.floor(y / 0.002))
    digest = hashlib.sha256(f"collection-v1:{cell}".encode()).digest()
    return "validation" if int.from_bytes(digest[:4], "big") % 5 == 0 else "train"


def sample_episode(skill, split, seed, object_asset=None, pose_mode=None):
    config = load_collection_config(skill)
    if split not in SPLITS or seed < 0:
        raise ValueError("Use train/validation/generalization and a nonnegative seed")
    assets = config["objects"]
    if object_asset is not None and object_asset not in assets:
        raise ValueError(
            f"{skill} does not support {object_asset}; choose {list(assets)}"
        )
    # Local RNG, split namespaces and a frozen spatial partition prevent reuse.
    rng = random.Random(f"{config['sampling_version']}:{skill}:{split}:{seed}")
    # Object selection has its own RNG so pinning the selected object in a child
    # recorder preserves exactly the same reset sample and scene fingerprint.
    asset = object_asset or random.Random(
        f"{config['sampling_version']}:{skill}:{split}:{seed}:object"
    ).choice(list(assets))
    region = config["objects"][asset].get("workspace", config["workspace"])
    for _ in range(10000):
        x = rng.uniform(*region["x_m"])
        y = rng.uniform(*region["y_m"])
        if split == "generalization":
            # Outward strips, with a gap from the ID support (not a new seed only).
            sign = rng.choice((-1, 1))
            axis = "y_m" if region["y_m"][0] != region["y_m"][1] else "x_m"
            edge = region[axis][0 if sign < 0 else 1]
            outside = edge + sign * rng.uniform(0.003, 0.008)
            if axis == "y_m":
                y = outside
            else:
                x = outside
            break
        if position_partition(x, y) == split:
            break
    else:
        raise RuntimeError("No reset in the requested spatial partition")
    yaw = rng.uniform(*region["yaw_deg"])
    if split == "generalization":
        yaw += rng.choice((-1, 1)) * config.get("generalization_yaw_extra_deg", 5.0)
    if pose_mode is not None:
        if pose_mode not in ("yaw", "fixed", "xy", "xy_yaw"):
            raise ValueError(f"Unknown pose mode {pose_mode}")
        if pose_mode in ("fixed", "yaw"):
            x, y = (sum(region[axis]) / 2 for axis in ("x_m", "y_m"))
        if pose_mode in ("fixed", "xy"):
            yaw = 0.
    sample = dict(
        skill=skill,
        split=split,
        seed=seed,
        object_asset=asset,
        position_m=[x, y, config["objects"][asset].get("spawn_z_m", config["spawn_z_m"])],
        yaw_deg=yaw, pose_mode=pose_mode,
        sampling_version=config["sampling_version"],
        partition_cell_m=0.002,
        material_stiffness_scale=(
            rng.uniform(0.85, 1.15) if config.get("deformable") else 1.0
        ),
    )
    # Fingerprint excludes split/seed so identical scenes are identifiable.
    physical = {
        k: sample[k]
        for k in (
            "skill",
            "object_asset",
            "position_m",
            "yaw_deg",
            "material_stiffness_scale",
        )
    }
    sample["scene_fingerprint"] = hashlib.sha256(
        json.dumps(physical, sort_keys=True).encode()
    ).hexdigest()
    return sample


def object_safety(skill, asset, signal="depth"):
    if signal not in ("force", "depth"):
        raise ValueError("Safety signal must be force or depth")
    config = load_collection_config(skill)
    entry = config["objects"][asset]
    from ..actor.assets import asset_properties

    spec = asset_properties(collection_asset_path(config, asset))
    return SafetyConfig(
        signal=signal,
        normal_force_per_pad_n=spec["limits"]["normal_force_per_pad_n"],
        max_depth_mm=entry["max_depth_mm"],
        unsafe_consecutive_steps=config["unsafe_consecutive_steps"],
        contact_on_mm=config["contact_on_mm"],
        contact_off_mm=config["contact_off_mm"],
        contact_establish_steps=config["contact_establish_steps"],
    )


def summarize_collection(records):
    """Describe collected attempts. No validation success rate or composition score."""
    observed = [
        r["collection"]
        for r in records
        if r.get("collection") is not None and r.get("recording_success", True)
    ]
    completed = [
        r["completion_steps"]
        for r in observed
        if r.get("task_completed") and r.get("completion_steps") is not None
    ]
    unsafe = sum(bool(r["unsafe_episode"]) for r in observed)
    # Older archives have no independent physical-success contract. Do not infer
    # it from task_completed, expert completion, or successful file recording.
    evaluated = [r for r in observed if "task_success" in r]
    successes = sum(bool(r["task_success"]) for r in evaluated)
    usable = [r for r in observed if "collection_usable" in r]
    return dict(
        scope="data_collection_quality_only",
        attempted_episodes=len(records),
        recorded_episodes=len(observed),
        recording_failures=len(records) - len(observed),
        episodes_with_partial_diagnostics=sum(
            r.get("collection") is not None and not r.get("recording_success", True)
            for r in records
        ),
        unsafe_episodes=unsafe,
        unsafe_grasp_rate=unsafe / len(observed) if observed else None,
        unsafe_grasp_rate_denominator=len(observed),
        task_completed_episodes=len(completed),
        task_success_episodes=successes,
        task_success_evaluated_episodes=len(evaluated),
        task_success_unavailable_episodes=len(observed) - len(evaluated),
        collection_usable_episodes=sum(bool(r["collection_usable"]) for r in usable),
        collection_usable_evaluated_episodes=len(usable),
        mean_completion_steps=sum(completed) / len(completed) if completed else None,
        mean_completion_steps_denominator=len(completed),
        mean_episode_steps=(
            sum(r["episode_steps"] for r in observed) / len(observed)
            if observed
            else None
        ),
        metric_unit="simulation_outer_steps",
        real_robot_duration_unit="seconds",
        benchmark_evaluation_connected=False,
    )


@configclass
class GraspSceneCfg(BaseSceneCfg):
    target: RigidObjectCfg | None = None
    fixture: AssetBaseCfg | None = None
    sponge_visual: AssetBaseCfg | None = None
    left_support: AssetBaseCfg | None = None


@configclass
class GraspTaskCfg(BaseTaskCfg):
    skill: str = "stable_lift_hold"
    object_asset: str = "H3_weight_block"
    negative_control: bool = False
    xense_depth_limit_mm: float = 0.8
    split: str = "train"
    safety_signal: str = "depth"
    deformable: bool = False
    collection_config: dict | None = None
    sample_data: dict | None = None

    def configure_collection(self, pose_mode=None):
        self.collection_config = load_collection_config(self.skill)
        self.sample_data = sample_episode(
            self.skill, self.split, self.seed, self.object_asset, pose_mode
        )
        entry = self.collection_config["objects"][self.object_asset]
        self.collection_config["control"].update(entry.get("control", {}))
        self.xense_depth_limit_mm = object_safety(
            self.skill, self.object_asset, self.safety_signal
        ).max_depth_mm

    def __post_init__(self):
        super().__post_init__()
        from ..actor.physics import ActorPhysicsCfg, ContactMaterialCfg

        p = self.sim.physics
        p.collision_decimation = self.collection_config["objects"][self.object_asset].get(
            "collision_decimation", p.collision_decimation)
        p.solver_cfg.integrator = "implicitfast"
        p.solver_cfg.use_mujoco_contacts = False
        p.solver_cfg.nconmax, p.solver_cfg.njmax = 2048, 8192
        if not self.deformable:
            p.solver_cfg.cone = "elliptic"
            p.solver_cfg.impratio = 100.0
        p.default_shape_cfg.gap = 0.0001
        arm_drive = self.collection_config["objects"][self.object_asset].get("arm_drive", {})
        self.robot.robot.actuators["panda_arm"].stiffness = arm_drive.get("stiffness", 1600.0)
        self.robot.robot.actuators["panda_arm"].damping = arm_drive.get("damping", 160.0)
        self.robot.actual_ik_calibration = False
        self.robot.gripper_offset = 0.1128
        self.robot.curobo_backend = "websocket"
        self.robot.curobo_time_dilation_factor = 0.5
        root = ASSETS_ROOT / "embodiments/franka"
        self.robot.robot.spawn.usd_path = str(root / "franka_xensews_skill.usda")
        self.robot.curobo_yaml = str(root / "curobo_skill.yml")
        ke = (
            1500.0
            if self.deformable
            else (2500.0 if self.skill == "blind_explore_grasp" else 50000.0)
        )
        damping = 0.5 if self.deformable else 100.0
        physical = self.collection_config["objects"][self.object_asset].get("physics_contact", {})
        ke = physical.get("stiffness_n_m", ke)
        damping = physical.get("damping_n_s_m", damping)
        self.actor_physics = {
            name: ActorPhysicsCfg(
                path=selector,
                material=ContactMaterialCfg(stiffness=ke, damping=damping),
            )
            for name, selector in [
                ("target", "*/target/*"),
                ("gel", "*/SkillGelCollider"),
            ]
        }
        self.actor_physics["gel"].material.friction = 1.6
        physical = self.collection_config["objects"][self.object_asset].get("physics_contact", {})
        for properties in self.actor_physics.values():
            properties.material.contact_dimension = physical.get("contact_dimensions")
            properties.material.torsional_friction_radius_m = physical.get("torsional_friction_m")



class TactileGraspMeasurements:
    def __init__(self, cfg, **kwargs):
        self.skill_call = None
        self.phase = "reset"
        self.metrics, self.history, self.failures = {}, [], set()
        self._geometry_revision = 0
        self._rigid_sensor_mesh = None
        self._observation_stamp = None
        self.replaying = False
        self._fixture_mesh = None
        self.tactile_mesh_dynamic = cfg.deformable or cfg.skill == "blind_explore_grasp"
        self.shell = cfg.collection_config["objects"][cfg.object_asset].get("shell", False)
        if cfg.deformable:
            from ..actor import SoftActor

            entry = cfg.collection_config["objects"][cfg.object_asset]
            if self.shell:
                from ..actor.shell_actor import ShellActor
                self.soft_target = ShellActor.from_asset(
                    self, collection_asset_path(cfg.collection_config, cfg.object_asset),
                    object_cfg=cfg.scene.sponge_visual)
            else:
                self.soft_target = SoftActor.from_asset(
                    self, collection_asset_path(cfg.collection_config, cfg.object_asset),
                    object_cfg=cfg.scene.sponge_visual,
                    material_scale=cfg.sample_data["material_stiffness_scale"],
                    material=entry.get("soft_material"))
                rest = self.soft_target.mesh["rest_nodes"][self.soft_target.mesh["tets"]]
                self._rest_tet_determinants = np.linalg.det(rest[:, 1:] - rest[:, :1])
            self.asset_spec = self.soft_target.properties
            with newton_builder_world_hook(self._add_soft_target):
                super().__init__(cfg, **kwargs)
        else:
            super().__init__(cfg, **kwargs)
        if cfg.skill == "blind_explore_grasp":
            fixture = self._actor_manager.actors["fixture"]
            vertices, faces = fixture.collision_mesh()
            pose = fixture.get_pose()
            self._fixture_mesh = (vertices @ pose.R.T + pose.p, faces)

    def _add_soft_target(self, builder, world, position, orientation):
        if world != 0:
            raise ValueError("Tactile grasp supports one environment")
        self.soft_target.add_to_builder(builder)

    def _register_scene_actors(self):
        super()._register_scene_actors()
        if self.cfg.deformable:
            self._actor_manager.add_soft_actor(self.soft_target)

    def _reset_actors(self):
        self._contact_servo = None
        self.prism = self._actor_manager.actors["target"]
        spec = asset_properties(collection_asset_path(self.cfg.collection_config, self.cfg.object_asset))
        self.object_info = {"dimensions_m": spec["dimensions_m"]}
        entry = self.cfg.collection_config["objects"][self.cfg.object_asset]
        if "grasp_z_m" in entry:
            self.prism.cfg.contact_points = [
                Pose(
                    (0, 0, entry["grasp_z_m"]),
                    self.cfg.collection_config["control"]["grasp_orientation_wxyz"],
                )
                .to_transformation_matrix()
                .tolist()
            ]
        self.phase = "settle"
        self.metrics, self.history, self.failures = {}, [], set()
        self._observation_stamp = None
        self._geometry_revision += 1
        self.reference, self.hold_time, self.finished = None, 0.0, False
        self.completion_step = None
        self.hold_steps = 0
        self.skill_call = None
        sample = self.cfg.sample_data
        yaw = math.radians(sample["yaw_deg"])
        self.prism.set_pose(
            Pose(sample["position_m"], (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)))
        )
        self.initial_pose = self.prism.get_pose()
        self._planning_exclude_actors = {"target"}
        self.metadata.update(
            skill=self.cfg.skill,
            object_asset=self.cfg.object_asset,
            attachment=False,
            physical_dynamics=True,
            seed=self.cfg.seed,
            observation_contract=[
                "time_s",
                "ee_pose_wxyz",
                "finger_q_m",
                "rgb",
                "depth_mm",
                "flow_mm",
                "contact_established",
            ],
            expert_observes_target_pose=self.cfg.skill != "blind_explore_grasp",
            goal_evaluator_reads_simulator_state=True,
            tactile_force_role="collection_safety_signal_if_configured_not_physics_feedback",
            material_calibrated=False,
            negative_control=self.cfg.negative_control,
            scope="data_collection_only",
            benchmark_evaluation_connected=False,
            collection_sample=sample,
            split=self.cfg.split,
            collector="scripts/collect_data.py",
            expert=f"envs/{self.cfg.skill}.py",
            success_evaluator=f"envs/{self.cfg.skill}.py",
            success_contract_version="iterator_step_final_v3",
        )
        if self.cfg.skill != "blind_explore_grasp":
            self.metadata["observation_contract"].append("object_pose_wxyz")
            self.metadata["visible_pose_source"] = (
                "simulator_pose_for_collection_expert; replace_with_perception_on_robot"
            )
        if self._xense_manager:
            self._xense_manager.set_target_actor("target")

        self.begin_skill()

    def pre_move(self):
        """Ordinary preparation calls; move executes and checks each skill tick."""
        control = self.cfg.collection_config["control"]
        self.move(wait(self, control["initial_settle_steps"]), tag="settle")
        stable = 0
        for _ in range(control["open_max_steps"]):
            obs = self.move(
                wait(self, 1, opening_m=(2 * self._robot_manager.gripper_max_qpos)),
                tag="open",
            )
            stable = (
                stable + 1
                if abs(
                    obs["gripper_opening_m"]
                    - (2 * self._robot_manager.gripper_max_qpos)
                )
                < 0.0006
                else 0
            )
            if stable >= 3:
                return
        raise RuntimeError("Gripper opening did not converge during pre_move")

    def begin_skill(self):
        """Begin a local call without resetting the scene or the physics clock."""
        if self.skill_call is not None and self.skill_call.result is None:
            raise RuntimeError(
                "Finish or cancel the active skill before beginning another"
            )
        goal = dict(self.cfg.collection_config["goal"])
        if self.cfg.deformable:
            goal["max_compression_ratio"] = min(
                goal["max_compression_ratio"],
                self.asset_spec["limits"]["max_grasp_axis_compression_ratio"],
            )
        if self.cfg.skill == "blind_explore_grasp":
            # The evaluator derives clearance from the actual box collision mesh.
            goal["bottom_z_m"] = (
                float(self._fixture_mesh[0][:, 2].max())
                + self.cfg.collection_config["goal"]["clearance_m"]
            )
        self.skill_call = SkillCall(
            skill=self.cfg.skill,
            dt=self.cfg.sim.dt,
            goal=goal,
            safety=object_safety(
                self.cfg.skill, self.cfg.object_asset, self.cfg.safety_signal
            ),
            evaluate_goal=self.evaluate_goal,
            max_steps=self.cfg.collection_config["max_steps"],
            start_step=self.step_count,
            arm_id=self._robot_manager.arm_id,
            pad_ids=self._robot_manager.pad_ids,
        )
        self.collection_monitor = self.skill_call.monitor
        self.hold_progress = self.skill_call.hold
        self.failures = self.skill_call.failures
        self.metrics = self.skill_call.metrics
        self.history = self.skill_call.history
        self.initial_pose = self.prism.get_pose().clone()
        self.reference = None
        self.hold_steps = 0
        self.hold_time = 0.0
        self.completion_step = None
        self.finished = False
        self.phase = "ready"
        self._observation_stamp = None
        self.metadata["skill_start_world_step"] = self.step_count
        self.metadata["skill_arm_id"] = self._robot_manager.arm_id
        return self.skill_call

    def tactile_scene_mesh(self):
        # All surfaces are expressed in the moving target frame. The same ray
        # returns the nearest target/box hit, without exposing a contact label.
        if self.cfg.deformable:
            vertices, faces = self.prism.sensor_mesh()
        else:
            if self._rigid_sensor_mesh is None:
                self._rigid_sensor_mesh = self.prism.sensor_mesh()
            vertices, faces = self._rigid_sensor_mesh
        if self._fixture_mesh is None:
            return vertices, faces
        pose = self.prism.get_pose()
        v, f = self._fixture_mesh
        return np.vstack([vertices, (v - pose.p) @ pose.R]).astype(
            np.float32
        ), np.vstack([faces, f + len(vertices)])

    def _get_observations(self):
        if not hasattr(self._robot_manager, "_arm_ids"):
            return {}
        stamp = (self.step_count, self._geometry_revision)
        if stamp == self._observation_stamp:
            return self._observation_cache
        local_step = (
            self.step_count - self.skill_call.start_step if self.skill_call else 0
        )
        obs = {
            "time_s": local_step * self.cfg.sim.dt,
            "step": local_step,
            "ee_pose_wxyz": self._robot_manager.get_ee_pose().tolist(),
            "finger_q_m": self._robot_manager.get_gripper_qpos(),
        }
        obs.update(
            grasp_pose_wxyz=self._robot_manager.get_gripper_center_pose().tolist(),
            gripper_opening_m=2 * self._robot_manager.get_gripper_qpos(),
            arm_id=self._robot_manager.arm_id,
            pad_ids=list(self._robot_manager.pad_ids),
        )
        if self._xense_manager:
            for key in ("rgb", "depth_mm", "flow_mm"):
                obs[key] = np.stack([f[key] for f in self._xense_manager.frames]).copy()
            gels = self._xense_manager.last_gel_poses_xyzw
            obs["tactile_surface_pose_wxyz"] = gels[:, [0, 1, 2, 6, 3, 4, 5]].tolist()
            sensor = self._xense_manager.sensors[0]
            obs["tactile_size_mm"] = [sensor.gel_w_mm, sensor.gel_h_mm]
        obs["contact_established"] = bool(
            self.skill_call
            and self.skill_call.monitor.contact_established_step is not None
        )
        if self.cfg.skill != "blind_explore_grasp":
            obs["object_pose_wxyz"] = self.prism.get_pose().tolist()
        self._observation_stamp, self._observation_cache = stamp, obs
        return obs

    def _on_step(self):
        self._geometry_revision += 1

    def step_check(self, observation):
        """Called by collection after physics and Xense update, never by step()."""
        if self.replaying or self.skill_call is None:
            return True
        if self.skill_call.result is not None:
            return False
        self._record_collection_step()
        self._observation_stamp = None
        return (
            not self.failures
            and self.step_count - self.skill_call.start_step < self.skill_call.max_steps
        )

    def final_check(self, observation):
        """Finalize once, requiring the current terminal geometry and hold state."""
        if self.skill_call is None:
            return False
        status = self.evaluate_goal(self.metrics, self.skill_call.goal)
        if not status.eligible or not self.metrics.get("bilateral_contact"):
            self.failures.add("final_goal_not_reached")
        if not self.skill_call.hold.success:
            self.failures.add("hold_incomplete")
        result = self.skill_call.finish()
        self.metadata.update(
            failures=list(result.failures),
            final_metrics=self.metrics,
            hold_time_s=self.hold_time,
            expert_finished=self.finished,
        )
        return result.success

    def _record_collection_step(self):
        pose = self.prism.get_pose()
        if self.cfg.deformable:
            verts, _ = self.prism.sensor_mesh()
        else:
            if self._rigid_sensor_mesh is None:
                self._rigid_sensor_mesh = self.prism.sensor_mesh()
            verts, _ = self._rigid_sensor_mesh
        world = verts @ pose.R.T + pose.p
        if not np.isfinite(world).all() or np.abs(world).max() > 2.0:
            self.failures.add("numerical_instability")
            raise RuntimeError("Object state left the physical workspace")
        bottom = float(world[:, 2].min())
        rel = pose.rebase(
            Pose.from_list(self._robot_manager.get_gripper_center_pose().tolist())
        )
        depths = np.zeros(2)
        forces = np.zeros(2)
        pressure = 0.0
        if self._xense_manager:
            frames = self._xense_manager.frames
            depths = np.array([float(f["depth_mm"].max()) for f in frames])
            forces = np.array(
                [float(np.abs(np.asarray(f["force"])[..., 2]).sum()) for f in frames]
            )
            # SDK nodal normal force / uniform gel sample area; this is an
            # uncalibrated tactile estimate, not Newton's contact pressure.
            s = self._xense_manager.sensors[0]
            area = (s.gel_w_mm * s.gel_h_mm * 1e-6) / len(frames[0]["force"])
            pressure = max(
                float(np.abs(np.asarray(f["force"])[..., 2]).max()) / area
                for f in frames
            )
        contact = self.collection_monitor.update(
            self.step_count - self.skill_call.start_step,
            depths.tolist(),
            forces.tolist(),
        )
        if (
            self.reference is None
            and self.collection_monitor.contact_established_step is not None
        ):
            self.reference = rel.clone()
        slip = angle = compression = 0.0
        min_volume = 1.0
        if self.reference is not None:
            slip = float(np.linalg.norm(rel.p - self.reference.p))
            angle = float(
                np.rad2deg(
                    np.arccos(
                        np.clip((np.trace(self.reference.R.T @ rel.R) - 1) / 2, -1, 1)
                    )
                )
            )
        if self.cfg.deformable and self.shell:
            compression = self.prism.shell_metrics()["compression_ratio"]
        if self.cfg.deformable and not self.shell:
            rest = self.prism._rest
            aligned = (self.prism.nodes() - pose.p) @ pose.R
            center_z = self.cfg.collection_config["objects"][self.cfg.object_asset][
                "grasp_z_m"
            ]
            fraction = 0.92 if self.cfg.object_asset == "G2_sponge" else 0.75
            band = (np.abs(rest[:, 0]) < 0.010) & (
                np.abs(rest[:, 2] - center_z) < 0.007
            )
            half = (rest[:, 1].max() - rest[:, 1].min()) / 2
            center_y = (rest[:, 1].max() + rest[:, 1].min()) / 2
            left, right = band & (rest[:, 1] < center_y - fraction * half), band & (
                rest[:, 1] > center_y + fraction * half
            )
            compression = float(
                1
                - (aligned[right, 1].mean() - aligned[left, 1].mean())
                / (rest[right, 1].mean() - rest[left, 1].mean())
            )
            t = self.soft_target.mesh["tets"]
            a = self.prism.nodes()[t]
            min_volume = float(
                (np.linalg.det(a[:, 1:] - a[:, :1]) / self._rest_tet_determinants).min()
            )
        failures = []
        if min_volume <= 0:
            failures.append("inverted_tetrahedron")
        lift = float(pose.p[2] - self.initial_pose.p[2])
        measurements = dict(
            bottom_z_m=bottom,
            lift_m=lift,
            slip_m=slip,
            tilt_deg=angle,
            compression_ratio=compression,
            min_tet_volume_ratio=min_volume,
            phase=self.phase,
            depth_mm=depths.tolist(),
            sdk_force_n=forces.tolist(),
            sdk_peak_pressure_pa=pressure,
        )
        if self.cfg.collection_config['control'].get('hold_after_arrival', False):
            measurements['hold_ready'] = self.phase == 'hold'
        self.metrics = self.skill_call.update(
            self.step_count,
            measurements,
            depths.tolist(),
            forces.tolist(),
            failures=failures,
            reference_ready=self.reference is not None,
            contact=contact,
        )
        self.hold_steps = self.hold_progress.hold_steps
        self.hold_time = self.hold_steps * self.cfg.sim.dt
        self.completion_step = self.hold_progress.first_completion_step
        if (
            self.step_count % self.cfg.collection_config.get("diagnostic_interval", 240)
            == 0
        ):
            print("SKILL_STEP", self.cfg.skill, json.dumps(self.metrics), flush=True)

    @staticmethod
    def evaluate_goal(metrics, goal):
        raise NotImplementedError("Each skill owns evaluate_goal() in envs/<name>.py")

    def skill_result(self):
        return self.skill_call.result if self.skill_call else None

    def collection_summary(self):
        # Recording quality consumes the physical result; it does not define it.
        summary = self.collection_monitor.summary()
        result = self.skill_result()
        summary.update(
            scope="data_collection_quality_only",
            success_contract_version="iterator_step_final_v3",
            task_success=bool(result and result.success),
            expert_finished=self.finished,
            task_completed=bool(result and result.success),
            completion_steps=result.completion_step if result else None,
            episode_steps=result.steps if result else self.hold_progress.last_step,
            completion_simulated_seconds=(
                result.completion_step * self.cfg.sim.dt
                if result and result.completion_step
                else None
            ),
            metric_unit="skill_local_simulation_outer_steps",
            failures=list(result.failures) if result else sorted(self.failures),
            split=self.cfg.split,
            sample=self.cfg.sample_data,
            collection_usable=bool(self.finished and result and result.success),
            benchmark_evaluation_connected=False,
        )
        return summary
