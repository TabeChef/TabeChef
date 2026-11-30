"""Experimental empty paper cup shell using the current SoftActor interface."""

import numpy as np

from .actor import Actor
from .assets import asset_path, asset_properties
from .soft_actor import SoftActor, SoftActorCfg


class ShellActor(SoftActor):
    """Newton membrane and bending shell; material parameters are uncalibrated."""

    @classmethod
    def from_asset(cls, task, asset, *, object_cfg, **kwargs):
        folder = asset_path(asset)
        info = asset_properties(folder)
        if folder.name != "G3_paper_cup" and info.get("mode") != "soft_shell":
            raise ValueError(f"Unsupported shell asset: {folder}")
        with np.load(folder / "shell_model.npz", allow_pickle=False) as archive:
            prototype = {key: archive[key] for key in archive.files}
        rest = prototype["rest_positions"].copy()
        rest[:, 2] -= rest[:, 2].min()
        mesh = dict(rest_nodes=rest.astype(np.float32),
                    faces=prototype["faces"].astype(np.int32))
        for key in ("visual_faces", "visual_triangles", "visual_weights", "visual_offsets"):
            if key in prototype:
                mesh[key] = prototype[key]
        cfg = SoftActorCfg(name="target", object_cfg=object_cfg, visual_mesh_path="Surface")
        actor = cls(task, cfg, mesh, prototype)
        actor.properties = info
        prior = info.get("shell_material", {})
        actor.physical_mass_kg = float(info.get("mass", actor.physical_mass_kg))
        for key in ("young", "nu", "thickness", "contact_radius_m", "damping"):
            if key in prior:
                setattr(actor, key, float(prior[key]))
        if (not np.isfinite([actor.physical_mass_kg, actor.young, actor.nu,
                             actor.thickness, actor.contact_radius_m, actor.damping]).all()
                or min(actor.physical_mass_kg, actor.young, actor.thickness) <= 0
                or not -1 < actor.nu < .5 or min(actor.contact_radius_m, actor.damping) < 0):
            raise ValueError("Invalid shell mass or material")
        return actor

    def _surface(self, nodes):
        """Carry the original visual skin on live shell triangles, including its rim."""
        if "visual_triangles" not in self.mesh:
            return nodes.copy()
        triangles = nodes[self.mesh["visual_triangles"]]
        tangent = triangles[:, 1] - triangles[:, 0]
        tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-15)
        normal = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-15)
        bitangent = np.cross(normal, tangent)
        basis = np.stack([tangent, bitangent, normal], axis=1)
        return (np.einsum("ni,nij->nj", self.mesh["visual_weights"], triangles)
                + np.einsum("ni,nij->nj", self.mesh["visual_offsets"], basis))

    def __init__(self, task, cfg, mesh, prototype):
        # A shell has triangles rather than tetrahedra. Reuse SoftActor's pose,
        # particle state and visual methods, with its own builder implementation.
        Actor.__init__(self, task, cfg)
        self.mesh = mesh
        self.prototype = prototype
        self._rest = mesh["rest_nodes"]
        self.particle_start = None
        self._visual_topology_written = False
        self.physical_mass_kg = 0.006
        self.young = 1e9
        self.nu = 0.3
        self.thickness = 0.0006
        self.contact_radius_m = 0.0002
        self.damping = 1e-5
        faces = mesh["faces"]
        self._validate_indices(faces, 3, len(self._rest), "faces")
        edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
        _, first, counts = np.unique(np.sort(edges, axis=1), axis=0,
                                     return_index=True, return_counts=True)
        self._boundary_edges = edges[first[counts == 1]]
        triangles = self._rest[faces].astype(float)
        edges = triangles[:, 1:] - triangles[:, :1]
        basis_x = edges[:, 0] / np.linalg.norm(edges[:, 0], axis=1)[:, None]
        normal = np.cross(edges[:, 0], edges[:, 1])
        normal /= np.linalg.norm(normal, axis=1)[:, None]
        basis_y = np.cross(normal, basis_x)
        rest_matrix = np.stack([np.einsum("nki,ni->nk", edges, basis_x),
                                np.einsum("nki,ni->nk", edges, basis_y)], axis=1)
        self.rest_inverse = np.linalg.inv(rest_matrix)
        self.rest_area = np.linalg.norm(np.cross(edges[:, 0], edges[:, 1]), axis=1) / 2

    def add_to_builder(self, builder):
        import warp as wp

        if self.particle_start is not None:
            raise RuntimeError("Shell already added to a Newton builder")
        self.particle_start = builder.particle_count
        edge_start = len(builder.edge_indices)
        density = self.physical_mass_kg / self.rest_area.sum()
        membrane = self.young * self.thickness
        builder.add_cloth_mesh(
            pos=wp.vec3(*self.init_pose.p), rot=wp.quat(*self.init_pose.q[[1, 2, 3, 0]]),
            scale=1.0, vel=wp.vec3(), vertices=self._rest.tolist(),
            indices=self.mesh["faces"].ravel().tolist(), density=density,
            tri_ke=membrane / (2 * (1 + self.nu)),
            tri_ka=membrane * self.nu / (1 - self.nu**2), tri_kd=self.damping,
            edge_ke=0.0, edge_kd=self.damping, particle_radius=self.contact_radius_m,
            label="ExperimentalPaperCupShell")
        # Prototype U=c*(theta-theta0)^2; Newton uses 0.5*k*delta_theta^2.
        lookup = {
            tuple(sorted(edge)): 2 * float(coefficient) / float(
                np.linalg.norm(self._rest[edge[1]] - self._rest[edge[0]]))
            for edge, coefficient in zip(self.prototype["bending_edges"],
                                          self.prototype["bend_energy_coefficient_j"])
        }
        for index in range(edge_start, len(builder.edge_indices)):
            edge = builder.edge_indices[index]
            local_edge = tuple(sorted(vertex - self.particle_start for vertex in edge[2:]))
            builder.edge_bending_properties[index] = (lookup.get(local_edge, 0.0), self.damping)

    def sensor_mesh(self):
        """Trace the same two-sided particle contact envelope, including the rim."""
        nodes = self.nodes()
        faces = self.mesh["faces"]
        triangles = nodes[faces]
        normals = np.zeros_like(nodes)
        area_normals = np.cross(triangles[:, 1] - triangles[:, 0],
                                triangles[:, 2] - triangles[:, 0])
        for corner in range(3):
            np.add.at(normals, faces[:, corner], area_normals)
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-15)
        vertices = np.vstack([nodes + self.contact_radius_m * normals,
                              nodes - self.contact_radius_m * normals])
        count = len(nodes)
        a, b = self._boundary_edges.T
        envelope_faces = np.vstack([
            faces, faces[:, ::-1] + count,
            np.column_stack([a, b, b + count]),
            np.column_stack([a, b + count, a + count])]).astype(np.int32)
        pose = self._fit_pose(nodes)
        return ((vertices - pose.p) @ pose.R).astype(np.float32), envelope_faces

    def shell_metrics(self):
        nodes = self.nodes()
        triangles = nodes[self.mesh["faces"]].astype(float)
        edges = np.transpose(triangles[:, 1:] - triangles[:, :1], (0, 2, 1))
        deformation = edges @ self.rest_inverse
        metric = np.einsum("nki,nkj->nij", deformation, deformation)
        strain = np.maximum((np.linalg.eigvalsh(metric)[:, -1] - 1) * 0.5, 0.0)
        pose = self._fit_pose(nodes)
        aligned = (nodes - pose.p) @ pose.R
        displacement = np.linalg.norm(aligned - self._rest, axis=1)
        axis = np.asarray([0., 1., 0.])
        if self.cfg.contact_points:
            axis = np.asarray(self.cfg.contact_points[0], dtype=float)[:3, 1]
            axis = axis / np.linalg.norm(axis)
        compression = max(0.0, 1 - np.ptp(aligned @ axis) / np.ptp(self._rest @ axis))
        return dict(shell_max_tensile_strain=float(strain.max()),
                    shell_damage_max=None, shell_damage_role="elastic_no_damage_model",
                    compression_ratio=float(compression),
                    shell_compression_axis_local=axis.tolist(),
                    shell_peak_nonrigid_displacement_m=float(displacement.max()),
                    shell_model_validated=False, shell_physical_mass_kg=self.physical_mass_kg,
                    shell_contents_model="empty_cup")
