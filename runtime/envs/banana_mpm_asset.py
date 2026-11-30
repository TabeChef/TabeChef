"""Rest geometry shared by the MPM particles and the deforming TacMind exterior."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import trimesh
from pxr import Usd, UsdGeom

from .actor.banana_mpm import SPACING

SOURCE = Path(__file__).resolve().parents[1] / "assets/third_assets_usd/TacMindCutting/banana"
RUNTIME = SOURCE.parents[2] / "assemblies/BananaPreparation/runtime/banana_visual_seams_v1"


@lru_cache(maxsize=1)
def exterior():
    manifest = json.loads((SOURCE / "manifest.json").read_text())
    bounds = np.asarray(manifest["bounds"])
    scale = 0.198 / (bounds[1, 0] - bounds[0, 0])
    triangles, texcoords, normals = [], [], []
    for i, meta in enumerate(manifest["pieces"]):
        stage = Usd.Stage.Open(str(RUNTIME / f"banana_piece_{i}.usda"))
        mesh = UsdGeom.Mesh(stage.GetPrimAtPath("/Body/Visual"))
        p = np.asarray(mesh.GetPointsAttr().Get()) + meta["centroid"]
        vertices = scale * np.column_stack(
            (
                -p[:, 2] - 0.043,
                p[:, 0] - bounds[:, 0].mean(),
                bounds[1, 1] - p[:, 1],
            )
        )
        faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
        skin = np.asarray(stage.GetPrimAtPath("/Body/Visual/skin").GetAttribute("indices").Get())
        st = np.asarray(UsdGeom.PrimvarsAPI(mesh).GetPrimvar("st").ComputeFlattened()).reshape(-1, 3, 2)
        n = np.asarray(mesh.GetNormalsAttr().Get()).reshape(-1, 3, 3)[skin]
        normals.append(np.stack((-n[..., 2], n[..., 0], -n[..., 1]), axis=-1))
        triangles.append(vertices[faces[skin]])
        texcoords.append(st[skin])
    return np.concatenate(triangles), np.concatenate(texcoords), np.concatenate(normals)


@lru_cache(maxsize=1)
def fruit_samples():
    tri, _, _ = exterior()
    shell = trimesh.Trimesh(tri.reshape(-1, 3).round(6), np.arange(tri.size // 3).reshape(-1, 3))
    if not shell.is_watertight:
        raise ValueError("TacMind exterior is open after joining the skin seams")
    low, high = shell.bounds
    grid = np.stack(
        np.meshgrid(*(np.arange(a + SPACING / 2, b, SPACING) for a, b in zip(low, high)), indexing="ij"),
        -1,
    ).reshape(-1, 3)
    inside = np.concatenate([shell.contains(batch) for batch in np.array_split(grid, 16)])
    return grid[inside].astype(np.float32)
