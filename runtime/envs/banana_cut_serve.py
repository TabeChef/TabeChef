"""One physical episode: pick knife, cut, dock knife, place bowl, serve four groups."""

import numpy as np
from scipy.spatial.transform import Rotation
from isaaclab.utils import configclass

from .banana_preparation import Task as CuttingTask, TaskCfg as CuttingTaskCfg, compose
from .banana_scene import OBJECTS, _write_wrapper
from .actor.assets import usd_cfg
from .utils import Pose
from .utils.skill import follow


@configclass
class TaskCfg(CuttingTaskCfg):
    serving_bowl_position: tuple = (.68, .04, .001)
    serving_bowl_force_n: float = 10.0
    serving_fruit_force_n: float = 1.0
    serving_fruit_force_ceiling_n: float = 14.0
    serving_bowl_rim_local: tuple = (.0825, 0., .082)
    serving_bowl_approach_m: float = .210
    serving_bowl_opening_m: float = .018
    serving_bowl_lift_m: float = .235
    serving_lift_m: float = .12
    serving_speed_m_s: float = .10
    serving_angular_speed_rad_s: float = .30
    serving_bowl_mass_kg: float = .30
    serving_fruit_density_kg_m3: float = 450.

    def __post_init__(self):
        super().__post_init__()
        # Recompute contacts at each substep: bowl impacts cannot reuse
        # outer-step contacts after the fruit has already bounced.
        self.sim.physics.collision_decimation = 1
        if not self.include_other_props:
            raise ValueError("The complete workflow requires the bowl and its container")
        path = _write_wrapper("serving_bowl", OBJECTS / "BananaServingBowl/object.usda", "/Asset/body")
        state = self.scene.bowl.init_state
        self.scene.bowl = usd_cfg("bowl", path, (.604, .32, .0061), quat=tuple(state.rot), collision=True)
        from isaaclab.sim import MassPropertiesCfg
        self.scene.bowl.spawn.mass_props = MassPropertiesCfg(mass=self.serving_bowl_mass_kg)
        for i in range(8):
            getattr(self.scene, f"banana_piece_{i}").spawn.mass_props = MassPropertiesCfg(
                density=self.serving_fruit_density_kg_m3)



class Task(CuttingTask):
    def _reset_actors(self):
        super()._reset_actors()
        self.bowl = self._actor_manager.actors["bowl"]
        self._dock_pose = self.knife.get_pose()
        self._tactile_names = ["knife"]
        self._sensor_meshes = {}
        self.metadata.update(task="banana_cut_serve", workflow_completed=[],
            knife_return_success=False, bowl_place_success=False, served_groups=[])
        from .banana_serving import ServingController
        self.serving = ServingController(self)
        from isaaclab_newton.physics import NewtonManager
        model = NewtonManager.get_model()
        masses = model.body_mass.numpy()
        self.metadata["serving_body_masses_kg"] = {name: float(masses[i])
            for i, name in enumerate(model.body_label)
            if name.rstrip("/").split("/")[-1] == "bowl" or "banana_piece_" in name}


    def set_tactile_targets(self, names):
        names = list(names)
        if not names or any(n not in self._actor_manager.actors for n in names):
            raise ValueError("Tactile targets must be existing scene actors")
        self._tactile_names = names
        if self._xense_manager is not None:
            self._xense_manager.set_target_actor(names[0])

    def tactile_scene_mesh(self):
        names = getattr(self, "_tactile_names", ["knife"])
        actors = self._actor_manager.actors
        reference = actors[names[0]].get_pose()
        vertices, faces, offset = [], [], 0
        for name in names:
            if name not in self._sensor_meshes:
                self._sensor_meshes[name] = actors[name].sensor_mesh()
            v, f = self._sensor_meshes[name]
            relative = compose(reference.inv(), actors[name].get_pose())
            vertices.append(np.asarray(v) @ relative.R.T + relative.p)
            faces.append(np.asarray(f) + offset)
            offset += len(v)
        return np.vstack(vertices).astype(np.float32), np.vstack(faces).astype(np.int32)

    def _move_knife_root(self, desired, phase):
        previous = None
        stable = 0
        def reached(observation):
            nonlocal previous, stable
            actual = self.knife.get_pose()
            speed = np.inf if previous is None else np.linalg.norm(actual.p-previous)/self.cfg.sim.dt
            previous = actual.p.copy()
            ready = (np.linalg.norm(actual.p-desired.p) < .0015 and
                Rotation.from_matrix(desired.R @ actual.R.T).magnitude() < .01 and speed < .003)
            stable = stable+1 if ready else 0
            return stable >= 12
        def target(observation, elapsed):
            relative = compose(self.knife.get_pose().inv(), self._robot_manager.get_ee_pose())
            return compose(desired, relative)
        ok = self.move(follow(self, target, timeout=14., until=reached,
            linear_limit=.03, angular_limit=.15, velocity_limit=.4,
            position_gain=4., acceleration_limit=1.5, jerk_limit=15., phase=phase), tag=phase)
        if not ok:
            self.failures.add(phase+"_tracking_failed")
        return bool(ok)

    def return_knife(self):
        self.set_tactile_targets(["knife"])
        current = self._robot_manager.get_ee_pose()
        if not self._move_ee(current.add_bias((0, 0, .12), "world"), "cut_retract"):
            return False
        above = self._dock_pose.add_bias((0, 0, .16), "world")
        blade_above = compose(above, self.points["blade_pose_knife"])
        self._planning_exclude_actors = {"knife"}
        if not self._move_ee(self._live_tool_target_to_ee(blade_above), "above_knife_rack"):
            return False
        if not self._move_knife_root(above, "knife_dock_align"):
            return False
        if not self._move_knife_root(self._dock_pose, "knife_dock_descend"):
            return False
        self._held = False
        if not self.move(self.atom.open_gripper(1., gripper_steps=60), tag="knife_release"):
            return False
        current = self._robot_manager.get_ee_pose()
        if not self.move(follow(self, current.add_bias((0, 0, .12), "world"), timeout=12.,
                linear_limit=.03, velocity_limit=.4, position_gain=4., phase="knife_retreat"), tag="knife_retreat"):
            return False
        self.phase = "knife_docked_settle"
        self.delay(60)
        pose = self.knife.get_pose()
        pairs = self.contacts.pairs()
        supported = any(any("/knife/" in p for p in pair) and
            any("/knife_rack/" in p for p in pair) for pair in pairs)
        position_error = float(np.linalg.norm(pose.p-self._dock_pose.p))
        angle = float(Rotation.from_matrix(pose.R @ self._dock_pose.R.T).magnitude())
        success = supported and position_error < .015 and angle < .1
        self.metadata["knife_return"] = dict(supported=supported,
            position_error_m=position_error, rotation_error_rad=angle, released=True)
        self.metadata["knife_return_success"] = bool(success)
        if not success:
            self.failures.add("knife_not_supported_in_rack")
        return bool(success)

    def _play_once(self):
        for name, action in (("pickup_knife", self.pickup_knife), ("cut_banana", self.cut_banana),
                ("return_knife", self.return_knife), ("place_bowl", self.serving.place_bowl),
                ("serve_bananas", self.serving.transfer_bananas)):
            if not action():
                return False
            self.metadata["workflow_completed"].append(name)
        return True

    def final_check(self, observation=None):
        return bool(super().final_check(observation)
            and self.metadata.get("knife_return_success")
            and self.metadata.get("bowl_place_success")
            and sorted(tuple(g) for g in self.metadata.get("served_groups", [])) == [(0,1), (2,3), (4,5), (6,7)]
            and self.metadata.get("serving", {}).get("all_four_in_bowl", False)
            and self.metadata.get("workflow_completed") == [
                "pickup_knife", "cut_banana", "return_knife", "place_bowl", "serve_bananas"])
