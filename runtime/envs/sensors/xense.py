"""XenseWS adapter for rigid gels and rigid or deforming target surfaces.

XenseWS is an SDK/FEM sensor, rather than an Isaac Lab ``SensorBase``.  The
simulator supplies a triangle mesh, two gel-frame poses, and a target frame.
Deforming targets refit their surface mesh before every sample; rigid targets
reuse their actor-local mesh. This module raycasts into the two gel planes and
passes the resulting depth fields to the Xense FEM runtime.  The returned
force is an observation only; it is deliberately not written back to Newton.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch


@dataclass
class XenseTactileCfg:
    """Configuration for the two g1ws pads on the configured gripper.

    The default frames are read from each finger's authored ``GelSurface``.
    Its +Z axis points into the rigid gel, matching the reference USB adapter.
    Explicit offsets, when provided, use meters and xyzw quaternions.
    """

    enabled: bool = True
    target_actor: str | None = None
    finger_body_names: tuple[str, str] = ("panda_leftfinger", "panda_rightfinger")
    gel_offsets: tuple[tuple[float, ...], tuple[float, ...]] | None = None
    depth_size: tuple[int, int] = (60, 100)
    render_size: tuple[int, int] = (200, 350)
    profile_name: str = "sensors/g1ws.xpack"
    runtime_python: str | None = None
    device: str = "cuda:0"
    # Compatibility flag: the rigid gel visuals are authored by the embodiment.
    visualize: bool = True
    fem_substeps: int = 1
    # Anti-alias indentation over one pixel (~0.29 mm), never the ray's
    # no-hit/separation sentinel. Keep both raw depth and FEM input for audit.
    depth_smoothing_sigma: float = 1.0


@dataclass
class XenseSensorBundle:
    """Pre-launch SDK objects used to satisfy the EGL initialization order."""

    runtime: Any
    sensors: list[Any]


def create_xense_bundle(cfg: XenseTactileCfg) -> XenseSensorBundle:
    """Initialize the SDK before Isaac/Kit creates its graphics context."""
    SensorProfile, SensorRuntime, asset_path = _import_xense(cfg)
    runtime = SensorRuntime()
    profile = SensorProfile.from_file(asset_path(cfg.profile_name), runtime=runtime)
    sensors = [
        profile.create_sensor(depth_size=cfg.depth_size, render_size=cfg.render_size)
        for _ in range(2)
    ]
    for sensor in sensors:
        sensor.set_sim(smooth_level=1, rgb_gain=1.0, bg_color=True)
    return XenseSensorBundle(runtime=runtime, sensors=sensors)


def _import_xense(cfg: XenseTactileCfg):
    root = Path(__file__).resolve().parents[2] / "third_party/xensews_sensor"
    vendor = root / "vendor/xense/python"
    if cfg.runtime_python:
        vendor = Path(cfg.runtime_python)
    if str(vendor) not in sys.path:
        sys.path.insert(0, str(vendor))
    try:
        from xensim_rs import SensorProfile, SensorRuntime, asset_path
    except ImportError as exc:  # pragma: no cover - exercised in Isaac env
        raise RuntimeError(
            "XenseWS SDK is unavailable. Expected vendored xensim_rs under "
            f"{vendor}. Install/use the NewtonBench xensews_sensor bundle."
        ) from exc
    return SensorProfile, SensorRuntime, asset_path


def _pose_matrix_xyzw(pose: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = Rotation.from_quat(np.asarray(pose[3:7], dtype=np.float64)).as_matrix()
    out[:3, 3] = pose[:3]
    return out


class XenseTactileManager:
    """Owns two XenseWS FEM sensors and exposes frame/force observations."""

    def __init__(self, task: Any, cfg: XenseTactileCfg, bundle: XenseSensorBundle | None = None):
        if not cfg.enabled:
            raise ValueError("XenseTactileManager must not be created with enabled=False")
        if len(task.scene.env_prim_paths) != 1:
            raise NotImplementedError("The initial XenseWS adapter supports num_envs=1 only")
        if cfg.fem_substeps < 1 or not np.isfinite(cfg.depth_smoothing_sigma) or cfg.depth_smoothing_sigma < 0:
            raise ValueError("fem_substeps must be positive and depth_smoothing_sigma nonnegative")
        self.task = task
        self.cfg = cfg
        self.device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
        self.wp_device = str(self.device)
        if bundle is None:
            # The SDK must be initialized before a Newton OpenGL/EGL context
            # in the reference application.  Headless Isaac Newton is safe
            # here; Kit users should pass create_xense_bundle() before launch.
            bundle = create_xense_bundle(cfg)
        self.runtime = bundle.runtime
        self.sensors = bundle.sensors
        self._wp = self._import_warp()
        self._mesh = None
        self._mesh_actor = None
        self.mesh_local_bounds = None
        self._finger_ids = None
        self._gel_offsets = self._read_gel_offsets()
        self._target_actor = cfg.target_actor
        self._build_sampling_grid()
        self.frames = self._read_frames()
        self.last_force = [np.asarray(sensor.get_force()).copy() for sensor in self.sensors]
        self.last_sample_depth = np.zeros((2, self.sensors[0].depth_size[1], self.sensors[0].depth_size[0]), dtype=np.float32)
        self.last_fem_depth = np.zeros_like(self.last_sample_depth)
        self.last_gel_poses_xyzw = np.zeros((2, 7), dtype=np.float32)
        self.last_gel_poses_xyzw[:, 6] = 1.0

    @staticmethod
    def _import_warp():
        import warp as wp
        return wp

    def _build_sampling_grid(self):
        wp = self._wp
        width, height = self.sensors[0].depth_size
        self.max_depth_mm = float(self.sensors[0].max_penetration_mm)
        self.inset = self.max_depth_mm * 0.001 + 1e-6
        x = ((np.arange(width) + 0.5) / width - 0.5) * self.sensors[0].gel_w_mm * 0.001
        y = ((np.arange(height) + 0.5) / height - 0.5) * self.sensors[0].gel_h_mm * 0.001
        xx, yy = np.meshgrid(x, y)
        origins = np.c_[xx.ravel(), yy.ravel(), np.full(xx.size, self.inset)]
        self.origins = wp.array(origins, dtype=wp.vec3, device=self.wp_device)
        self.depth = wp.empty((2, width * height), dtype=float, device=self.wp_device)

    def _read_gel_offsets(self):
        if self.cfg.gel_offsets is not None:
            offsets = np.asarray(self.cfg.gel_offsets, dtype=np.float32)
        else:
            from pxr import UsdGeom
            from scipy.spatial.transform import Rotation

            stage = self.task.scene.stage
            root = self.task.scene.env_prim_paths[0] + "/Robot/"
            offsets = []
            for name in self.cfg.finger_body_names:
                bodies = [p for p in stage.Traverse() if p.GetName() == name
                          and str(p.GetPath()).startswith(root)]
                if len(bodies) != 1:
                    raise ValueError(f"Expected one {name} body below {root}, got {len(bodies)}")
                surface = bodies[0].GetChild("GelSurface")
                if not surface.IsValid():
                    raise ValueError(f"Missing GelSurface on {bodies[0].GetPath()}")
                matrix = np.asarray(UsdGeom.Xformable(surface).GetLocalTransformation()).T
                offsets.append(np.r_[matrix[:3, 3], Rotation.from_matrix(matrix[:3, :3]).as_quat()])
            offsets = np.asarray(offsets, dtype=np.float32)
        if offsets.shape != (2, 7) or not np.isfinite(offsets).all():
            raise ValueError("gel_offsets must be two finite xyz+xyzw poses")
        if not np.allclose(np.linalg.norm(offsets[:, 3:], axis=1), 1.0, atol=1e-5):
            raise ValueError("gel_offsets quaternions must have unit length")
        return torch.as_tensor(offsets, dtype=torch.float32, device=self.device)

    def _read_frames(self):
        frames = []
        for sensor in self.sensors:
            force = np.asarray(sensor.get_force()).copy()
            frames.append({
                "rgb": np.asarray(sensor.get_image()).copy(),
                "depth_mm": np.asarray(sensor.get_depth()).copy(),
                "flow_mm": np.asarray(sensor.get_flow()).copy(),
                "force": force,
                "resultant_force_local_n": force.reshape(-1, 3).sum(axis=0),
                "resultant_force_norm_n": float(np.linalg.norm(force.reshape(-1, 3).sum(axis=0))),
                "force_norm": float(np.linalg.norm(force)),
                "force_field_l2_n": float(np.linalg.norm(force)),
            })
        return frames

    def audit_metadata(self):
        """Report the loaded profile, not nominal dimensions from a brochure."""
        import hashlib
        _, _, asset_path = _import_xense(self.cfg)
        profile = Path(asset_path(self.cfg.profile_name))
        s = self.sensors[0]
        return dict(profile=self.cfg.profile_name,
            profile_sha256=hashlib.sha256(profile.read_bytes()).hexdigest(),
            adapter_name=self.runtime.adapter_name,
            gel_w_mm=float(s.gel_w_mm), gel_h_mm=float(s.gel_h_mm),
            max_penetration_mm=float(s.max_penetration_mm),
            depth_size=list(s.depth_size), mesh_size=list(s.mesh_size),
            flow_size=list(s.flow_size), render_size=list(s.render_size),
            grid_pitch_mm=[s.gel_w_mm/s.depth_size[0],s.gel_h_mm/s.depth_size[1]],
            depth_input="negative_indentation_mm; positive_is_separation",
            depth_output="positive_indentation_mm",
            force_output="uncalibrated_SDK_local_nodal_output; separate_from_solver_contact_force",
            force_norm="legacy_field_l2; resultant_force_norm_n is norm_of_signed_vector_sum")

    def set_target_actor(self, name: str | None):
        self._target_actor = name
        self._mesh = None
        self._mesh_actor = None

    def _resolve_fingers(self):
        if self._finger_ids is not None:
            return self._finger_ids
        robot = self.task.scene["robot"]
        names = list(self.cfg.finger_body_names)
        try:
            ids, _ = robot.find_bodies(names, preserve_order=True)
        except Exception:
            ids = []
        if len(ids) != 2:
            for candidate in (("left_finger", "right_finger"), ("panda_leftfinger", "panda_rightfinger")):
                try:
                    found, _ = robot.find_bodies(list(candidate), preserve_order=True)
                    if len(found) == 2:
                        ids = found
                        break
                except Exception:
                    continue
        if len(ids) != 2:
            available = getattr(robot, "body_names", "unknown")
            raise RuntimeError(f"Cannot locate two Franka finger bodies {names}; available={available}")
        self._finger_ids = ids
        return ids

    def _ensure_mesh(self):
        if self._mesh is not None and self._mesh_actor == self._target_actor:
            return
        if not self._target_actor:
            raise RuntimeError("XenseWS target_actor is unset; call set_target_actor() after task reset")
        actor = self.task._actor_manager.actors.get(self._target_actor)
        if actor is None:
            raise KeyError(f"XenseWS target actor {self._target_actor!r} is not registered")
        provider = getattr(self.task, "tactile_scene_mesh", actor.sensor_mesh)
        vertices, triangles = provider()
        if len(vertices) == 0 or len(triangles) == 0:
            raise ValueError(f"XenseWS target actor {self._target_actor!r} has an empty mesh")
        wp = self._wp
        self.mesh_local_bounds = np.asarray(vertices, dtype=np.float32).min(0), np.asarray(vertices, dtype=np.float32).max(0)
        self._mesh = wp.Mesh(
            points=wp.array(np.asarray(vertices, dtype=np.float32), dtype=wp.vec3, device=self.wp_device),
            indices=wp.array(np.asarray(triangles, dtype=np.int32).reshape(-1), dtype=wp.int32, device=self.wp_device),
        )
        self._mesh_actor = self._target_actor

    def reset(self):
        for sensor in self.sensors:
            sensor.reset()
        self.frames = self._read_frames()
        self.last_force = [frame["force"].copy() for frame in self.frames]

    def gel_poses_xyzw(self):
        """Read the calibrated pad frames at the current articulation state."""
        ids = self._resolve_fingers()
        robot = self.task.scene["robot"]
        fingers = robot.data.body_pose_w.torch[0, ids]
        pos, quat = _combine_frame_transforms_xyzw(
            fingers[:, :3], fingers[:, 3:], self._gel_offsets[:, :3], self._gel_offsets[:, 3:]
        )
        return torch.cat((pos, quat), dim=-1).contiguous()

    def update(self):
        # Physics/Warp and Torch may use different CUDA streams. Snapshot the
        # completed physics pose before composing gel frames or invoking the SDK.
        if self.device.type == 'cuda':
            self._wp.synchronize_device(self.wp_device)
            torch.cuda.synchronize(self.device)
        self._ensure_mesh()
        target = self.task._actor_manager.actors[self._target_actor]
        dynamic = getattr(self.task, "tactile_mesh_dynamic", hasattr(self.task, "tactile_scene_mesh"))
        if getattr(target, "deformable", False) or dynamic:
            provider = getattr(self.task, "tactile_scene_mesh", target.sensor_mesh)
            vertices, _ = provider()
            self._mesh.points.assign(np.asarray(vertices, dtype=np.float32))
            self._mesh.refit()
        pose_provider = getattr(self.task, "tactile_target_pose", None)
        pose = target.get_pose() if pose_provider is None else pose_provider(target)
        target_pose = pose.totensor(device=self.device)
        # Isaac body pose uses xyzw; Pose.totensor is wxyz, so normalize here.
        target_xyzw = torch.cat((target_pose[:3], target_pose[4:], target_pose[3:4])).unsqueeze(0)
        gels = self.gel_poses_xyzw()
        wp = self._wp
        stream = None
        if self.device.type == "cuda":
            stream = wp.stream_from_torch(torch.cuda.current_stream(self.device))
        launch_kwargs = dict(
            dim=self.depth.shape,
            inputs=[self._mesh.id, wp.from_torch(gels, dtype=wp.transform),
                    wp.from_torch(target_xyzw, dtype=wp.transform), self.origins,
                    self.inset, self.inset + 0.001, self.depth],
            device=self.wp_device,
        )
        if stream is None:
            wp.launch(_sample_depth, **launch_kwargs)
        else:
            with wp.ScopedStream(stream):
                wp.launch(_sample_depth, **launch_kwargs)
        # ``depth.numpy()`` is a host transfer.  Synchronize the Warp device
        # explicitly so the Xense SDK never consumes a previous frame while
        # Isaac Lab and Torch use a different CUDA stream.
        wp.synchronize_device(self.wp_device)
        width, height = self.sensors[0].depth_size
        depth = self.depth.numpy().reshape(2, height, width).clip(-self.max_depth_mm, 1.0)
        self.last_sample_depth = np.asarray(depth, dtype=np.float32).copy()
        gels_np = gels.detach().cpu().numpy().copy()
        norms=np.linalg.norm(gels_np[:,3:],axis=1)
        if not np.isfinite(gels_np).all() or np.any(norms<1e-8):
            self.task.metadata['xense_invalid_pose']=dict(gels=gels_np.tolist(),
                fingers=self.task.scene["robot"].data.body_pose_w.torch[0, self._resolve_fingers()].detach().cpu().numpy().tolist())
            raise RuntimeError('Xense received an invalid current physics pose')
        self.last_gel_poses_xyzw = gels_np.copy()
        target_np = target_xyzw[0].detach().cpu().numpy()
        target_matrix = _pose_matrix_xyzw(target_np)
        for index, (sensor, field, gel) in enumerate(zip(self.sensors, depth, gels_np)):
            relative = np.linalg.inv(_pose_matrix_xyzw(gel)) @ target_matrix
            relative[:3, 3] *= 1000.0
            relative[1, :] *= -1.0
            relative[:, 1] *= -1.0
            if self.cfg.depth_smoothing_sigma:
                from scipy.ndimage import gaussian_filter
                field = -gaussian_filter(np.maximum(-field, 0.0), self.cfg.depth_smoothing_sigma)
            self.last_fem_depth[index] = field
            try:
                sensor.step(field, obj_pose=relative, sensor_pose=np.eye(4), nstep=self.cfg.fem_substeps)
            except ValueError:
                self.task.metadata["xense_failure"] = {
                    "sensor": index, "depth_range_mm": [float(field.min()), float(field.max())],
                    "object_in_sensor_mm": relative.tolist(),
                }
                raise
        self.frames = self._read_frames()
        self.last_force = [frame["force"].copy() for frame in self.frames]
        return self.frames

    def get_observations(self) -> dict[str, Any]:
        # Keep the task observation compact: the initial grasp adapter exposes
        # force only.  RGB/depth/flow remain available in ``self.frames`` for
        # diagnostics and future sensor policies.
        return {
            "force": [frame["force"] for frame in self.frames],
            "force_norm": np.asarray([frame["force_norm"] for frame in self.frames], dtype=np.float32),
            "target_actor": self._target_actor,
        }

    def close(self):
        self.sensors.clear()
        self._mesh = None


def _sample_depth(mesh, gels, target, origins, inset, limit, depth):
    """Placeholder replaced below after importing Warp at module load."""
    raise RuntimeError("Warp kernel was not initialized")


def _combine_frame_transforms_xyzw(pos_a, quat_a, pos_b, quat_b):
    """Compose poses in Isaac's xyzw convention without TorchScript/NVRTC."""
    ax, ay, az, aw = quat_a.unbind(-1)
    bx, by, bz, bw = quat_b.unbind(-1)
    quat = torch.stack((
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ), dim=-1)
    # Rotate pos_b by quat_a using the vector form of q*v*q^-1.
    cross_1 = torch.cross(quat_a[..., :3], pos_b, dim=-1)
    rotated = pos_b + 2.0 * (aw.unsqueeze(-1) * cross_1 + torch.cross(quat_a[..., :3], cross_1, dim=-1))
    return pos_a + rotated, quat


try:
    import warp as wp

    @wp.kernel
    def _sample_depth(mesh: wp.uint64, gels: wp.array(dtype=wp.transform),
                      target: wp.array(dtype=wp.transform), origins: wp.array(dtype=wp.vec3),
                      inset: float, limit: float, depth: wp.array2d(dtype=float)):
        finger, pixel = wp.tid()
        relative = wp.transform_multiply(wp.transform_inverse(target[0]), gels[finger])
        origin = wp.transform_point(relative, origins[pixel])
        # Same signed-depth convention as xensews_sensor/usb_insert/tactile.py:
        # +Z is into the gel; a hit inside it produces negative SDK input.
        direction = wp.transform_vector(relative, wp.vec3(0.0, 0.0, -1.0))
        hit = wp.mesh_query_ray(mesh, origin, direction, limit)
        value = float(1.0)
        if hit.result:
            value = (hit.t - inset) * 1000.0
        depth[finger, pixel] = value
except Exception:  # pragma: no cover - Warp is installed in Isaac environments
    pass


__all__ = ["XenseTactileCfg", "XenseSensorBundle", "XenseTactileManager", "create_xense_bundle"]
