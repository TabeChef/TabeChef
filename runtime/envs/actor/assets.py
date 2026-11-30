"""Shared actor asset metadata, USD configuration and articulated geometry loading."""

from __future__ import annotations

from pathlib import Path
import hashlib
import json
import numpy as np
from math import isfinite
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from isaaclab.assets import RigidObjectCfg


def asset_path(asset):
    from envs.utils.paths import OBJECTS_ROOT

    path = Path(asset)
    if not path.is_absolute():
        path = (OBJECTS_ROOT / "skill_task" / "legacy" / path
                if path.suffix and len(path.parts) == 1 else OBJECTS_ROOT / path)
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def asset_properties(folder):
    folder = asset_path(folder)
    if not (folder / "property.json").is_file():
        return json.loads((folder / "asset_spec.json").read_text())
    info = json.loads((folder / "property.json").read_text())
    path = folder / "object.usd"
    if hashlib.sha256(path.read_bytes()).hexdigest() != info["usd_sha256"]:
        raise RuntimeError(f"USD/property checksum mismatch: {path}")
    info["source"] = str(path)
    info["sha256"] = info["annotation_source_sha256"]
    return info


def asset_cfg(
    asset,
    *,
    name="target",
    pos=(0.4, 0, 0.15),
    rot=(0.0, 0.0, 0.0, 1.0),
    visual_only=False,
):
    """Build a scene declaration from an asset's authored entry and body mode."""
    import isaaclab.sim as sim_utils
    from isaaclab.assets import AssetBaseCfg

    folder = asset_path(asset)
    info = asset_properties(folder)
    if visual_only:
        entry = info["visual_entry"]
    else:
        entry = info["physics_entry"]
    path = asset_path(folder.parent / entry)
    if visual_only or info["mode"] == "static_fixture":
        return AssetBaseCfg(
            prim_path=f"{{ENV_REGEX_NS}}/{name}",
            spawn=sim_utils.UsdFileCfg(usd_path=str(path)),
            init_state=AssetBaseCfg.InitialStateCfg(pos=pos, rot=rot),
        )
    if info["mode"] != "rigid":
        raise ValueError(f"Use SoftActor for deformable dynamics: {folder}")
    return usd_cfg(name, path, pos, quat=rot)


def load_asset(folder):
    from pxr import Usd, UsdGeom

    info = asset_properties(folder)
    stage = Usd.Stage.Open(info["source"])
    cache = UsdGeom.XformCache()
    meshes = {}
    for role, part in info["parts"].items():
        mesh = UsdGeom.Mesh(stage.GetPrimAtPath(part["visual_path"]))
        transform = (
            np.linalg.inv(
                np.asarray(
                    cache.GetLocalToWorldTransform(stage.GetPrimAtPath(part["path"]))
                ).T
            )
            @ np.asarray(cache.GetLocalToWorldTransform(mesh.GetPrim())).T
        )
        vertices = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
        vertices = vertices @ transform[:3, :3].T + transform[:3, 3]
        indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
        offset = 0
        faces = []
        for count in mesh.GetFaceVertexCountsAttr().Get():
            poly = indices[offset : offset + count]
            offset += count
            faces.extend([poly[0], poly[i], poly[i + 1]] for i in range(1, count - 1))
        meshes[role] = (vertices, np.asarray(faces))
    return info, meshes


def usd_cfg(
    name: str,
    asset: str | Path,
    pos,
    quat=(0.0, 0.0, 0.0, 1.0),
    density: float | None = None,
    *,
    mass: float | None = None,
    collision: bool | None = None,
) -> RigidObjectCfg:
    """Build a rigid actor, preserving authored mass/inertia unless overridden.

    All current task configs use
    the same asset-root resolution handled by :class:`UsdFileCfg` while still
    exposing ordinary ``RigidObjectCfg`` fields to ``BaseTask``.
    """
    import isaaclab.sim as sim_utils
    from isaaclab.assets import RigidObjectCfg

    if density is not None and mass is not None:
        raise ValueError("Specify either density or mass, not both")
    if any(
        value is not None and (value <= 0 or not isfinite(value))
        for value in (density, mass)
    ):
        raise ValueError("Mass and density overrides must be finite and positive")
    path = asset_path(asset)
    return RigidObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/{name}",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(path),
            rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(),
            collision_props=(
                sim_utils.UsdPhysicsCollisionCfg(collision_enabled=collision)
                if collision is not None
                else None
            ),
            mass_props=(
                sim_utils.MassCfg(density=density)
                if density is not None
                else (
                    sim_utils.MassCfg(mass=mass, density=0.0)
                    if mass is not None
                    else None
                )
            ),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=pos, rot=quat),
    )
