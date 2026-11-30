"""Newton tetrahedral soft actor implementation."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.utils import configclass

from .actor import Actor, ActorCfg
from ..utils.paths import OBJECTS_ROOT
from ..utils.transforms import Pose

if TYPE_CHECKING:
    from .._base_task import BaseTask


@configclass
class SoftActorCfg(ActorCfg):
    """Visual asset plus an actor-local tetrahedral mesh (metres).

    NPZ requires ``rest_nodes`` and ``tets``. Optional ``faces``, ``weights``
    and ``vertex_tets`` describe a barycentrically embedded visual skin.
    Without a skin the tetrahedral boundary is used. USD must be visual-only.
    """

    mesh_path: str | Path | None = None
    visual_mesh_path: str = "Surface"
    density_kg_m3: float = 150.0
    young_modulus_pa: float = 5000.0
    poisson_ratio: float = 0.35
    tet_damping: float = 0.1
    particle_radius_m: float = 0.0


class SoftActor(Actor):
    """Newton particles with the same public pose/point API as ``Actor``.

    Call ``add_to_builder`` in the Newton world hook before finalization.
    Like Actor, this adapter represents one instance, not an environment batch.
    Pose and registered point frames use a best-fit rigid frame; point helpers
    are planning anchors, not material points that follow local strain.
    ``set_pose`` moves the current shape; ``reset`` restores the rest shape.
    Neither is used to attach the actor during simulated manipulation.
    """

    deformable = True

    def __init__(self, task: "BaseTask", cfg: SoftActorCfg, mesh: dict | None = None):
        if not isinstance(cfg, SoftActorCfg):
            raise TypeError("SoftActor requires SoftActorCfg")
        super().__init__(task, cfg)
        if isinstance(cfg.object_cfg, RigidObjectCfg):
            raise ValueError(
                "SoftActor visual must use AssetBaseCfg, not RigidObjectCfg"
            )
        values = [
            cfg.density_kg_m3,
            cfg.young_modulus_pa,
            cfg.poisson_ratio,
            cfg.tet_damping,
            cfg.particle_radius_m,
        ]
        if (
            not np.isfinite(values).all()
            or min(values[:2]) <= 0
            or not -1 < cfg.poisson_ratio < 0.5
            or min(values[3:]) < 0
        ):
            raise ValueError("Invalid soft material parameters")
        if mesh is None:
            if cfg.mesh_path is None:
                raise ValueError(
                    "SoftActor requires mesh or mesh_path; a visual USD is insufficient"
                )
            with np.load(cfg.mesh_path, allow_pickle=False) as archive:
                mesh = {key: archive[key] for key in archive.files}
        self.mesh = {key: np.array(value, copy=True) for key, value in mesh.items()}
        self._rest = np.asarray(self.mesh["rest_nodes"], dtype=np.float32)
        tets = np.asarray(self.mesh["tets"])
        if (
            self._rest.ndim != 2
            or self._rest.shape[1] != 3
            or len(self._rest) < 4
            or not np.isfinite(self._rest).all()
        ):
            raise ValueError("rest_nodes must be finite (N,3) vertices")
        self._validate_indices(tets, 4, len(self._rest), "tets")
        tets = tets.astype(np.int32)
        volumes = np.linalg.det(self._rest[tets[:, 1:]] - self._rest[tets[:, :1]])
        if not np.all(volumes > 0):
            raise ValueError("Tetrahedra must have positive, nonzero rest volumes")
        self.mesh["tets"] = tets
        self.mesh["rest_nodes"] = self._rest
        has_skin = "weights" in self.mesh or "vertex_tets" in self.mesh
        if has_skin:
            weights = np.asarray(self.mesh["weights"], dtype=np.float32)
            indices = np.asarray(self.mesh["vertex_tets"])
            self._validate_indices(indices, 4, len(self._rest), "vertex_tets")
            if (
                weights.shape != indices.shape
                or not np.isfinite(weights).all()
                or not np.allclose(weights.sum(1), 1, atol=1e-5)
            ):
                raise ValueError(
                    "Skin weights must be finite affine barycentric weights"
                )
            self.mesh["weights"], self.mesh["vertex_tets"] = weights, indices.astype(
                np.int32
            )
            vertex_count = len(weights)
        else:
            vertex_count = len(self._rest)
            if "faces" not in self.mesh:
                faces = tets[:, [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]]].reshape(
                    -1, 3
                )
                _, inverse, counts = np.unique(
                    np.sort(faces, axis=1),
                    axis=0,
                    return_inverse=True,
                    return_counts=True,
                )
                self.mesh["faces"] = faces[counts[inverse] == 1]
        self._validate_indices(np.asarray(self.mesh["faces"]), 3, vertex_count, "faces")
        self.mesh["faces"] = np.asarray(self.mesh["faces"], dtype=np.int32)
        self.particle_start: int | None = None
        self._visual_topology_written = False

    @staticmethod
    def _validate_indices(indices, width, count, name):
        if (
            indices.ndim != 2
            or indices.shape[1] != width
            or not len(indices)
            or not np.issubdtype(indices.dtype, np.integer)
            or indices.min() < 0
            or indices.max() >= count
        ):
            raise ValueError(
                f"Invalid {name}: expected nonempty integer (N,{width}) indices in [0,{count})"
            )

    @classmethod
    def from_asset(
        cls,
        task,
        asset,
        *,
        name="target",
        object_cfg,
        material_scale=1.0,
        tet_damping=0.02,
        material=None,
    ):
        """Load authored tetrahedra, layered material arrays and visual metadata."""
        from .assets import asset_path, asset_properties

        folder = asset_path(asset)
        info = asset_properties(folder)
        if not info["mode"].startswith("soft"):
            raise ValueError(f"Expected a deformable actor asset: {folder}")
        if not np.isfinite(material_scale) or material_scale <= 0:
            raise ValueError("Material scale must be positive and finite")
        mesh_path = asset_path(folder.parent / info["physics_data"])
        with np.load(mesh_path, allow_pickle=False) as archive:
            mesh = {key: archive[key] for key in archive.files}
        if info.get("material_data"):
            with np.load(
                asset_path(folder.parent / info["material_data"]), allow_pickle=False
            ) as archive:
                mesh.update({key: archive[key] for key in archive.files})
            for key in ("tet_k_mu_pa", "tet_k_lambda_pa"):
                mesh[key] = mesh[key].astype(float) * material_scale
        prior = {**info["material_prior"], **(material or {})}
        cfg = SoftActorCfg(
            name=name,
            object_cfg=object_cfg,
            mesh_path=mesh_path,
            visual_mesh_path=info.get("visual_mesh_path", "Surface"),
            density_kg_m3=prior["density_kg_m3"],
            young_modulus_pa=prior["young_modulus_pa"] * material_scale,
            poisson_ratio=prior["poisson_ratio"],
            tet_damping=tet_damping,
        )
        actor = cls(task, cfg, mesh)
        actor.properties = info
        return actor

    @classmethod
    def from_usd_file(
        cls, task, name, asset_path, pose, density=1000.0, *, mesh_path=None, **material
    ):
        """Load a visual USD and its prepared tet/skin NPZ; no implicit tetrahedralization."""
        path = Path(asset_path)
        if not path.is_absolute():
            path = OBJECTS_ROOT / path
        if not path.is_file():
            raise FileNotFoundError(path)
        cfg = SoftActorCfg(
            name=name,
            mesh_path=mesh_path or path.with_name("newton_mesh.npz"),
            density_kg_m3=density,
            object_cfg=AssetBaseCfg(
                prim_path=f"{{ENV_REGEX_NS}}/{name}",
                spawn=sim_utils.UsdFileCfg(usd_path=str(path)),
                init_state=AssetBaseCfg.InitialStateCfg(
                    pos=tuple(pose.p), rot=tuple(pose.q[[1, 2, 3, 0]])
                ),
            ),
            **material,
        )
        return cls(task, cfg)

    @classmethod
    def from_box(
        cls,
        task,
        name,
        pose,
        size=(0.05, 0.05, 0.05),
        mass=0.1,
        *,
        cells=(4, 4, 4),
        **material,
    ):
        """Create a regular tetrahedral box, centered on its actor origin."""
        from itertools import permutations

        size, cells = np.asarray(size, dtype=float), np.asarray(cells)
        if (
            size.shape != (3,)
            or not np.isfinite(size).all()
            or np.any(size <= 0)
            or cells.shape != (3,)
            or not np.issubdtype(cells.dtype, np.integer)
            or np.any(cells < 1)
            or not np.isfinite(mass)
            or mass <= 0
        ):
            raise ValueError(
                "Box requires positive size/mass and three positive integer cell counts"
            )
        shape = tuple(cells + 1)
        nodes = np.stack(
            np.meshgrid(
                *[np.linspace(-s / 2, s / 2, c + 1) for s, c in zip(size, cells)],
                indexing="ij",
            ),
            axis=-1,
        ).reshape(-1, 3)
        tets = []
        for cell in np.ndindex(tuple(cells)):
            for axes in permutations(range(3)):
                vertex = np.asarray(cell).copy()
                tet = [np.ravel_multi_index(tuple(vertex), shape)]
                for axis in axes:
                    vertex[axis] += 1
                    tet.append(np.ravel_multi_index(tuple(vertex), shape))
                tets.append(tet)
        tets = np.asarray(tets, dtype=np.int32)
        negative = np.linalg.det(nodes[tets[:, 1:]] - nodes[tets[:, :1]]) < 0
        tets[negative] = tets[negative][:, [0, 2, 1, 3]]
        cfg = SoftActorCfg(
            name=name,
            density_kg_m3=mass / float(np.prod(size)),
            visual_mesh_path="geometry/mesh",
            object_cfg=AssetBaseCfg(
                prim_path=f"{{ENV_REGEX_NS}}/{name}",
                spawn=sim_utils.MeshCuboidCfg(size=tuple(size)),
                init_state=AssetBaseCfg.InitialStateCfg(
                    pos=tuple(pose.p), rot=tuple(pose.q[[1, 2, 3, 0]])
                ),
            ),
            **material,
        )
        return cls(task, cfg, mesh={"rest_nodes": nodes, "tets": tets})

    def add_to_builder(self, builder) -> None:
        """Append this instance's particles/tetrahedra before Newton finalization."""
        import newton
        import warp as wp

        if self.particle_start is not None:
            raise RuntimeError(
                "SoftActor is already bound; create a separate actor for each instance"
            )
        pose, cfg = self.init_pose, self.cfg
        start = builder.particle_count
        tet_start = len(builder.tet_materials)
        builder.add_soft_mesh(
            pos=wp.vec3(*pose.p),
            rot=wp.quat(*pose.q[[1, 2, 3, 0]]),
            scale=1.0,
            vel=wp.vec3(0, 0, 0),
            mesh=newton.TetMesh(
                vertices=self._rest, tet_indices=self.mesh["tets"].ravel()
            ),
            density=cfg.density_kg_m3,
            k_mu=cfg.young_modulus_pa / (2 * (1 + cfg.poisson_ratio)),
            k_lambda=cfg.young_modulus_pa
            * cfg.poisson_ratio
            / ((1 + cfg.poisson_ratio) * (1 - 2 * cfg.poisson_ratio)),
            k_damp=cfg.tet_damping,
            particle_radius=cfg.particle_radius_m,
            label=cfg.name,
        )
        if builder.particle_count - start != len(self._rest):
            raise RuntimeError("Newton particle count differs from the actor mesh")
        if "particle_mass_kg" in self.mesh:
            masses = self.mesh["particle_mass_kg"]
            mu, lam = self.mesh["tet_k_mu_pa"], self.mesh["tet_k_lambda_pa"]
            if (
                masses.shape != (len(self._rest),)
                or mu.shape != (len(self.mesh["tets"]),)
                or lam.shape != mu.shape
                or not all(np.isfinite(a).all() for a in (masses, mu, lam))
                or np.any(masses <= 0)
                or np.any(mu <= 0)
                or np.any(lam + 2 * mu / 3 <= 0)
            ):
                raise ValueError(
                    "Invalid authored particle masses or tetrahedral materials"
                )
            builder.particle_mass[start : start + len(masses)] = masses.tolist()
            for i, (shear, lame) in enumerate(zip(mu, lam)):
                builder.tet_materials[tet_start + i] = (
                    float(shear),
                    float(lame),
                    cfg.tet_damping,
                )
        self.particle_start = start

    def _states(self):
        from isaaclab_newton.physics import NewtonManager

        states = (NewtonManager.get_state_0(), NewtonManager.get_state_1())
        if states[0] is None:
            raise RuntimeError(
                "SoftActor particles require a finalized Newton simulation"
            )
        return tuple(state for state in states if state is not None)

    def nodes(self):
        if self.particle_start is None:
            return (self._rest @ self.init_pose.R.T + self.init_pose.p).astype(
                np.float32
            )
        state = self._states()[0]
        return state.particle_q.numpy()[
            self.particle_start : self.particle_start + len(self._rest)
        ].copy()

    def write_nodes(self, nodes):
        """Set this actor's world-space nodes in both buffers and zero only its velocities."""
        import warp as wp

        nodes = np.asarray(nodes, dtype=np.float32)
        if nodes.shape != self._rest.shape or not np.isfinite(nodes).all():
            raise ValueError(f"Invalid particle state for {self.cfg.name}")
        if self.particle_start is None:
            raise RuntimeError("Call add_to_builder before writing particle states")
        for state in self._states():
            values = wp.array(nodes, dtype=wp.vec3, device=state.particle_q.device)
            wp.copy(
                state.particle_q,
                values,
                dest_offset=self.particle_start,
                count=len(nodes),
            )
            wp.copy(
                state.particle_qd,
                wp.zeros_like(values),
                dest_offset=self.particle_start,
                count=len(nodes),
            )

    def _fit_pose(self, nodes):
        center, rest_center = nodes.mean(0), self._rest.mean(0)
        u, _, vh = np.linalg.svd((self._rest - rest_center).T @ (nodes - center))
        correction = np.eye(3)
        correction[-1, -1] = np.linalg.det(vh.T @ u.T)
        rotation = vh.T @ correction @ u.T
        matrix = np.eye(4)
        matrix[:3, :3], matrix[:3, 3] = rotation, center - rotation @ rest_center
        return Pose.from_matrix(matrix)

    def get_pose(self, type="pose"):
        pose = (
            self.init_pose.clone()
            if self.particle_start is None
            else self._fit_pose(self.nodes())
        )
        return pose.to_transformation_matrix() if type == "matrix" else pose

    def set_pose(self, pose: Pose) -> None:
        if self.particle_start is None:
            super().set_pose(pose)
            return
        nodes = self.nodes()
        current = self._fit_pose(nodes)
        self.write_nodes(((nodes - current.p) @ current.R) @ pose.R.T + pose.p)

    def reset(self) -> None:
        if self.particle_start is not None:
            self.write_nodes(self._rest @ self.init_pose.R.T + self.init_pose.p)

    def _surface(self, nodes):
        if "weights" not in self.mesh:
            return nodes.copy()
        return np.einsum(
            "ni,nij->nj", self.mesh["weights"], nodes[self.mesh["vertex_tets"]]
        )

    def surface_world(self):
        return self._surface(self.nodes())

    def sensor_mesh(self):
        nodes = self.nodes()
        pose = self._fit_pose(nodes)
        return ((self._surface(nodes) - pose.p) @ pose.R).astype(np.float32), self.mesh[
            "faces"
        ].copy()

    def collision_mesh(self):
        return self.sensor_mesh()

    def deformation_metrics(self):
        nodes = self.nodes()
        pose = self._fit_pose(nodes)
        displacement = (nodes - pose.p) @ pose.R - self._rest
        return {
            "max_nonrigid_displacement_m": float(
                np.linalg.norm(displacement, axis=1).max()
            ),
            "rms_nonrigid_displacement_m": float(
                np.sqrt((displacement**2).sum(1).mean())
            ),
        }

    def update_visual(self) -> None:
        """Write the live surface in mesh-local coordinates, preserving parent transforms."""
        from pxr import UsdGeom, Vt

        root = self.cfg.object_cfg.prim_path.replace(
            "{ENV_REGEX_NS}", self.task.scene.env_prim_paths[0]
        )
        path = root.rstrip("/") + "/" + self.cfg.visual_mesh_path
        surface = UsdGeom.Mesh(self.task.scene.stage.GetPrimAtPath(path))
        if not surface:
            raise ValueError(f"SoftActor visual mesh not found: {path}")
        inverse = np.linalg.inv(
            np.asarray(
                UsdGeom.XformCache().GetLocalToWorldTransform(surface.GetPrim())
            ).T
        )
        points = self.surface_world() @ inverse[:3, :3].T + inverse[:3, 3]
        if not self._visual_topology_written:
            faces = self.mesh.get("visual_faces", self.mesh["faces"])
            surface.GetFaceVertexCountsAttr().Set(
                Vt.IntArray.FromNumpy(np.full(len(faces), 3, dtype=np.int32))
            )
            surface.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(faces.ravel()))
            surface.GetSubdivisionSchemeAttr().Set("none")
            surface.GetNormalsAttr().Clear()
            self._visual_topology_written = True
        surface.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(points.astype(np.float32)))
        surface.GetExtentAttr().Set(
            Vt.Vec3fArray.FromNumpy(
                np.asarray([points.min(0), points.max(0)], dtype=np.float32)
            )
        )
