"""Publish native Newton recordings with synchronized Xense observations."""

import json
import os
from pathlib import Path
import tempfile

import numpy as np
from scipy.spatial.transform import Rotation

from envs.collection_io import write_archive
from envs.sensors.pose_capture import XenseForPoses


JOINT_NAMES = (*(f"panda_joint{i}" for i in range(1, 8)),
               *(f"panda_finger_joint{i}" for i in (1, 2)))
TACTILE_FIELDS = ("rgb", "depth_mm", "flow_mm", "force", "resultant_force_local_n")


def gel_poses(body_poses, local_transforms):
    rotation = Rotation.from_quat(body_poses[:, 3:])
    positions = body_poses[:, :3] + rotation.apply(local_transforms[:, :3, 3])
    orientation = rotation * Rotation.from_matrix(local_transforms[:, :3, :3])
    return np.column_stack((positions, orientation.as_quat()))


class NativeEpisode:
    def __init__(self, task, targets, initial_target, dt, fps, *, kind, skill_id=None, render_profile=None, physics_scene=None):
        self.task, self.kind, self.skill_id = task, kind, skill_id
        self.dt, self.fps = dt, fps
        self.render_profile = render_profile
        self.physics_scene = physics_scene
        self.bridge = XenseForPoses(targets, initial_target,
                                   device=render_profile["device"] if render_profile else "cpu")
        self.samples = []

    def capture(self, step, phase, stage, joint_pos, joint_target, hand, gels,
                target_name, target_pose, actor_poses, *, operation_force_n=None, operation_slip_mm=None):
        if self.samples and step <= self.samples[-1]["step"]:
            raise ValueError("Native samples must have increasing step indices")
        frames = self.bridge.sample(target_name, target_pose, gels)
        signals = {key: np.stack([pad[key] for pad in frames]) for key in TACTILE_FIELDS}
        if not all(np.isfinite(value).all() for value in signals.values()):
            raise RuntimeError("Xense returned a non-finite sample")
        self.samples.append(dict(step=step, phase=phase, workflow_stage=stage,
            joint_pos=joint_pos, joint_target_pos=joint_target,
            ee_pose_wxyz=hand[[0, 1, 2, 6, 3, 4, 5]],
            gel_poses_xyzw=gels, tactile_target_actor=target_name,
            actor_pose_wxyz=np.asarray(actor_poses)[:, [0, 1, 2, 6, 3, 4, 5]], **signals))
        if operation_force_n is not None:
            self.samples[-1]["operation_force_n"] = operation_force_n
            self.samples[-1]["operation_slip_mm"] = operation_slip_mm

    def close(self):
        self.bridge.manager.close()

    def save(self, output, seed, actor_names, success, metrics, *, completed=(), error=None,
             contact_observed=False, replay_arrays=None):
        output = Path(output)
        report_path = output.with_suffix(".json")
        if output.exists() or report_path.exists():
            raise FileExistsError(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        peak_depth = np.maximum.reduce([row["depth_mm"].max(axis=(1, 2)) for row in self.samples],
                                       initial=0) if self.samples else np.zeros(2)
        tactile_observed = bool(np.all(peak_depth > .001))
        safety = metrics.get("operation_force")
        unsafe = bool(safety and safety["unsafe"])
        success = success and len(self.samples) >= 2 and (tactile_observed or contact_observed) and not error and not unsafe
        report = dict(task=self.task, seed=seed, success=bool(success),
            error=error, abort_collection=bool(error), collection_kind=self.kind, skill_id=self.skill_id,
            full_episode=self.kind == "long_horizon", framecount=len(self.samples),
            peak_depth_mm=peak_depth.tolist(), both_tactile_pads_observed=tactile_observed,
            joint_state_source="simulator_observation",
            metadata=dict(metrics, workflow_completed=list(completed),
                          tactile=self.bridge.manager.audit_metadata()))
        if self.render_profile is not None:
            report["render_profile"] = self.render_profile
            report["tactile_sampling_device"] = str(self.bridge.manager.device)
        if self.physics_scene is not None:
            report["physics_scene"] = self.physics_scene
        if safety is not None:
            report["unsafe_grasp"] = unsafe
        with tempfile.TemporaryDirectory(dir=output.parent) as temp:
            pending = Path(temp) / "report.json"
            pending.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
            if not self.samples:
                os.link(pending, report_path)
                return report
            arrays = {key: np.asarray([row[key] for row in self.samples]) for key in self.samples[0]}
            arrays.update(task=self.task, dt=self.dt, fps=self.fps,
                          joint_names=JOINT_NAMES, actor_names=actor_names)
            if replay_arrays is not None:
                arrays.update(replay_arrays)
            archive = Path(temp) / "episode.npz"
            write_archive(archive, arrays)
            os.link(archive, output)
            try:
                os.link(pending, report_path)
            except OSError:
                output.unlink()
                raise
        return report
