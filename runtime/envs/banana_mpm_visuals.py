"""Continuous fruit surfaces extracted from each live MPM domain for Isaac RTX."""

import numpy as np
from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt
from scipy.spatial import cKDTree

from .actor.banana_mpm import SPACING


class FruitSurface:
    def __init__(self, stage, rest):
        self.stage, self.rest = stage, rest
        self.meshes = []
        mat = UsdShade.Material.Define(stage, "/World/Looks/BananaFlesh")
        surface = UsdShade.Shader.Define(stage, mat.GetPath().AppendChild("Flesh"))
        surface.CreateIdAttr("UsdPreviewSurface")
        reader = UsdShade.Shader.Define(stage, mat.GetPath().AppendChild("Pigment"))
        reader.CreateIdAttr("UsdPrimvarReader_float3")
        reader.CreateInput("varname", Sdf.ValueTypeNames.String).Set("displayColor")
        reader.CreateInput("fallback", Sdf.ValueTypeNames.Float3).Set(Gf.Vec3f(0.85, 0.67, 0.34))
        reader.CreateOutput("result", Sdf.ValueTypeNames.Float3)
        surface.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
            reader.ConnectableAPI(), "result"
        )
        for key, value in (
            ("roughness", 0.48),
            ("ior", 1.38),
            ("clearcoat", 0.08),
            ("clearcoatRoughness", 0.33),
        ):
            surface.CreateInput(key, Sdf.ValueTypeNames.Float).Set(value)
        mat.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), "surface")
        self.material = mat

    def update(self, task, q):
        for inactive in self.meshes[len(task.pieces) :]:
            inactive.MakeInvisible()
        for i, piece in enumerate(task.pieces):
            if not hasattr(piece, "render_surface"):
                piece.render_surface = piece.solver.create_particle_surface(
                    voxel_size=0.0015,
                    kernel_radius=SPACING * 2.4,
                    threshold=0.32,
                    mesh_smooth_iterations=3,
                    field_smooth_iterations=2,
                    max_grid_cells=1200000,
                )
            if i == len(self.meshes):
                mesh = UsdGeom.Mesh.Define(self.stage, f"/World/MPMBanana/Flesh_{i}")
                UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(self.material)
                mesh.CreateSubdivisionSchemeAttr("none")
                mesh.SetNormalsInterpolation("vertex")
                self.meshes.append(mesh)
            mesh = self.meshes[i]
            if mesh.GetVisibilityAttr().Get() == "invisible":
                mesh.MakeVisible()
            arrays = piece.solver.extract_particle_surface(piece.state, piece.render_surface).to_arrays()
            verts, faces, normals = [a.numpy() for a in arrays]
            v = (verts + task.origin).astype(np.float32)
            tri = faces.reshape(-1, 3)
            # Use rest-space pigmentation so longitudinal ridges and the three
            # locules on exposed cross sections travel with the fruit flesh.
            distance, near = cKDTree(q[piece.ids]).query(v, k=8)
            weights = 1 / (distance**2 + 0.0006**2)
            weights /= weights.sum(1, keepdims=True)
            ref = (self.rest[piece.ids[near]] * weights[:, :, None]).sum(1)
            t = ref[:, 1] / 0.099
            cx = 0.015 - 0.041 * t * t
            a, b = ref[:, 0] - cx, ref[:, 2] - 0.020
            angle, r = np.arctan2(b, a), np.hypot(a, b)
            radius = 0.019 * np.sqrt(np.maximum(0.03, 1 - t * t))
            radial = r / radius
            ribs = np.cos(5 * angle + 0.35 * np.sin(3 * t)) ** 6
            locules = np.exp(-(((radial - 0.24) / 0.12) ** 2)) * np.maximum(0, np.cos(3 * angle)) ** 4
            flecks = np.sin(2700 * r + 12 * angle) * np.sin(725 * ref[:, 1] + 6 * angle)
            outside = np.clip((radial - 0.68) * 4, 0, 1)
            color = (
                np.array([0.91, 0.78, 0.51])
                - outside[:, None] * [0.10, 0.13, 0.19]
                - (outside * ribs)[:, None] * [0.04, 0.055, 0.045]
                - (locules * (0.68 + 0.32 * flecks))[:, None] * [0.40, 0.36, 0.26]
            )
            with Sdf.ChangeBlock():
                mesh.CreatePointsAttr().Set(Vt.Vec3fArray.FromNumpy(v))
                mesh.CreateNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(normals))
                mesh.CreateFaceVertexCountsAttr().Set(
                    Vt.IntArray.FromNumpy(np.full(len(tri), 3, np.int32))
                )
                mesh.CreateFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(tri.ravel()))
                mesh.CreateDisplayColorPrimvar("vertex").Set(
                    Vt.Vec3fArray.FromNumpy(color.astype(np.float32))
                )
                mesh.CreateExtentAttr().Set(Vt.Vec3fArray.FromNumpy(np.array([v.min(0), v.max(0)])))


def cut_shell(triangles, plane):
    """Clip position, UV and normal together. Close only the new material face."""
    import trimesh
    from shapely import constrained_delaunay_triangles
    from shapely.geometry import Polygon

    n, offset = plane[:3], plane[3]
    distances = triangles[:, :, :3] @ n - offset
    keep = np.all(distances <= 0, axis=1)
    crossing = ~keep & np.any(distances <= 0, axis=1)
    clipped, segments = [], []
    for tri, d in zip(triangles[crossing], distances[crossing], strict=True):
        ring, edge = [], []
        for j in range(3):
            a, b = tri[j - 1], tri[j]
            if (d[j - 1] > 0) != (d[j] > 0):
                point = a + d[j - 1] / (d[j - 1] - d[j]) * (b - a)
                ring.append(point)
                edge.append(point[:3])
            if d[j] <= 0:
                ring.append(b)
        clipped.extend([ring[0], ring[k], ring[k + 1]] for k in range(1, len(ring) - 1))
        if len(edge) == 2:
            segments.append(edge)
    if not segments:
        return triangles[keep]
    # Round at sub-micron precision to reunite duplicate UV seam corners.
    curves = trimesh.load_path(np.asarray(segments).round(6)).discrete
    if not curves:
        raise ValueError("Could not close the fruit incision contour")
    basis = np.eye(3)[np.argmin(abs(n))]
    u = np.cross(n, basis)
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    axes = np.stack((u, v))
    perimeter = np.asarray(segments).reshape(-1, 3)
    perimeter_tree = cKDTree(perimeter @ axes.T)
    for loop in curves:
        polygon = Polygon(loop @ axes.T)
        for face in constrained_delaunay_triangles(polygon).geoms:
            xy = np.asarray(face.exterior.coords)[:3]
            # Triangulation uses rounded contour coordinates for connectivity.
            # Reuse the original rim positions so cap and skin share vertices.
            _, indices = perimeter_tree.query(xy)
            xyz = perimeter[indices]
            if np.dot(np.cross(xyz[1] - xyz[0], xyz[2] - xyz[0]), n) < 0:
                xyz = xyz[::-1]
            # Final column marks the new flesh subset.
            clipped.append(np.column_stack((xyz, np.zeros((3, 2)), np.tile(n, (3, 1)), np.ones(3))))
    return np.concatenate((triangles[keep], np.asarray(clipped)))


def refine_cut_face(triangles, plane):
    """Resolve the moving front on the cap and its matching textured boundary."""
    done = []
    todo = triangles
    while len(todo):
        p = todo[:, :, :3]
        in_plane = np.abs(p @ plane[:3] - plane[3]) < 1e-6
        lengths = np.linalg.norm(np.roll(p, -1, axis=1) - p, axis=2)
        lengths *= in_plane & np.roll(in_plane, -1, axis=1)
        split = lengths.max(axis=1) > SPACING
        done.append(todo[~split])
        tri = todo[split]
        edge = lengths[split].argmax(axis=1)
        rows = np.arange(len(tri))
        a, b, c = (tri[rows, (edge + j) % 3] for j in range(3))
        mid = (a + b) / 2
        todo = np.concatenate((np.stack((a, mid, c), axis=1), np.stack((mid, b, c), axis=1)))
    return np.concatenate(done)


class TacMindSurface:
    """Advect the original corner UVs and smooth normals with the MPM material."""

    def __init__(self, stage, rest):
        from .banana_mpm_asset import SOURCE, exterior

        self.stage, self.rest = stage, rest
        p, uv, normals = exterior()
        self.shell = np.concatenate((p, uv, normals, np.zeros((*uv.shape[:2], 1))), axis=2)
        self.parts = []
        self.materials = []
        for name in ("Skin", "Flesh"):
            mat = UsdShade.Material.Define(stage, "/World/Looks/TacMindBanana" + name)
            mat.GetPrim().GetReferences().AddReference(
                str(SOURCE / "piece_0.usd"), "/Piece/Materials/" + name
            )
            self.materials.append(mat)

    def _build(self, i, planes, ids, resolve_front=False):
        tri = self.shell
        # Group zero is the remainder. Other groups retain the high side of
        # their birth plane and the low side of each preceding incision.
        for j, plane in enumerate(planes if i == 0 else planes[:i]):
            tri = cut_shell(tri, -plane if i == j + 1 else plane)
            if resolve_front:
                tri = refine_cut_face(tri, plane)
        points, inverse = np.unique(tri[:, :, :3].reshape(-1, 3).round(7), axis=0, return_inverse=True)
        faces = inverse.reshape(-1, 3)
        mesh = UsdGeom.Mesh.Define(self.stage, f"/World/MPMBanana/TacMind_{i}")
        mesh.CreateSubdivisionSchemeAttr("none")
        mesh.SetNormalsInterpolation("faceVarying")
        mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(tri), 3, np.int32)))
        mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.ravel().astype(np.int32)))
        UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
            "st", Sdf.ValueTypeNames.TexCoord2fArray, "faceVarying"
        ).Set(Vt.Vec2fArray.FromNumpy(tri[:, :, 3:5].reshape(-1, 2).astype(np.float32)))
        binding = UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim())
        for kind, mat in enumerate(self.materials):
            subset = binding.CreateMaterialBindSubset(
                ("skin", "flesh")[kind], np.flatnonzero(tri[:, 0, 8] == kind).tolist()
            )
            UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(mat)
        binding.SetMaterialBindSubsetsFamilyType(UsdGeom.Tokens.partition)
        near, embedding = self._embedding(points, ids)
        return mesh, near, embedding, faces, tri[:, :, 5:8], points, tri[:, 0, 8].astype(bool)

    def _embedding(self, points, ids):
        # Local affine embeddings reproduce rigid transforms, including at the
        # original textured surface just outside the particle boundary.
        distance, near = cKDTree(self.rest[ids]).query(points, k=24)
        rel = (self.rest[ids[near]] - points[:, None]) / SPACING
        design = np.concatenate((np.ones((*near.shape, 1)), rel), axis=2)
        weights = 1 / (1 + (distance / SPACING) ** 2)
        weighted = design.transpose(0, 2, 1) * weights[:, None, :]
        return ids[near], np.linalg.pinv(weighted @ design) @ weighted

    def _weld_data(self, task, planes):
        # Both lips use identical material neighbors below the cut front.
        # Previously detached slices do not contribute to this embedding.
        i = len(task.pieces) - 1
        fronts = getattr(task, "cut_fronts", [])
        if not i or len(fronts) < i:
            return {}
        pairs = np.asarray(fronts[i - 1]["pairs"])
        centers = self.rest[pairs].mean(axis=1)
        ids = np.sort(np.r_[task.pieces[0].ids, task.pieces[i].ids])
        normal, offset = planes[-1, :3], planes[-1, 3]
        tree = cKDTree(centers)
        welds = {}
        for group in (0, i):
            points = self.parts[group][5]
            signed = points @ normal - offset
            band = np.maximum(0., 1. - np.abs(signed) / (3 * SPACING))
            band[np.abs(signed) < 1e-6] = 1.
            selected = np.flatnonzero(band > 0)
            flat = points[selected] - signed[selected, None] * normal
            _, links = tree.query(flat, k=min(4, len(pairs)))
            near, embed = self._embedding(points[selected], ids)
            welds[group] = selected, band[selected], links.reshape(len(selected), -1), near, embed
        return welds

    def _project_finger_contact(self, task, vertices, pads, pad_size, pad_depth=None):
        """Enforce the hard boundary on the skin extrapolated from interior MPM samples."""
        from scipy.spatial import ConvexHull
        from scipy.spatial.transform import Rotation
        from .banana_grasp_geometry import finger_geometry_from_task

        if not hasattr(self, "finger_planes"):
            self.finger_planes = [ConvexHull(f.vertices).equations for f in finger_geometry_from_task(task)]
        hand = task._robot_manager.get_gripper_center_pose()
        positions = task._robot_manager.get_qpos()[0].detach().cpu().numpy()
        joints = list(task._robot_manager.robot.joint_names)
        depths = (None, None) if pad_depth is None else pad_depth
        for name, sign, pad, planes, compression in zip(
            ("panda_finger_joint1", "panda_finger_joint2"), (1., -1.), pads, self.finger_planes, depths
        ):
            rotation = Rotation.from_quat(pad[3:]).as_matrix()
            local = (vertices - pad[:3]) @ rotation
            outside_pad = (abs(local[:, :2]) > np.asarray(pad_size) / 2).any(axis=1)
            if compression is not None:
                # The interior samples measure the local gel compression. An
                # extrapolated exterior vertex can extend farther into the
                # calibrated rubber than the contact solve permits.
                excess = np.maximum(local[:, 2] - compression, 0.)
                compressed = ~outside_pad & (local[:, 2] < .012) & (excess > 0.)
                vertices[compressed] -= np.minimum(excess[compressed], SPACING)[:, None] * rotation[:, 2]
            ids = np.flatnonzero(outside_pad & (np.linalg.norm(local, axis=1) < .085))
            if not len(ids):
                continue
            finger = (vertices[ids] - hand.p) @ hand.R
            finger[:, 1] -= sign * positions[joints.index(name)]
            distances = finger @ planes[:, :3].T + planes[:, 3]
            nearest = distances.argmax(axis=1)
            depth = -distances[np.arange(len(ids)), nearest]
            inside = depth > 0.
            if inside.any():
                # Preserve the physical trajectory. Correct at most one sampling
                # interval of exterior extrapolation, and retain the raw depth.
                self.housing_depth = max(self.housing_depth, float(depth.max()))
                normal = planes[nearest[inside], :3] @ hand.R.T
                vertices[ids[inside]] += np.minimum(depth[inside] + 1.e-6, SPACING)[:, None] * normal

    def update(self, task, q, *, grasp=None):
        self.housing_depth = 0.
        planes = np.asarray(task.cut_planes[: len(task.pieces) - 1])
        if len(self.parts) != len(task.pieces):
            for item in self.parts:
                item[0].MakeInvisible()
            self.parts = [self._build(i, planes, piece.ids, bool(getattr(task, "cut_fronts", [])))
                          for i, piece in enumerate(task.pieces)]
            self.welds = self._weld_data(task, planes)
            self.previous_holes = [None] * len(self.parts)
        for i, (mesh, near, embed, faces, source_normals, points, cap) in enumerate(self.parts):
            coefficients = embed @ q[near]
            holes = []
            if i in self.welds:
                front = task.cut_fronts[len(task.pieces) - 2]
                steps = np.asarray(front["broken_at"])
                opened = (steps >= 0) & (steps <= task.surface_sample_step)
                if not opened.all():
                    selected, band, links, shared, embedding = self.welds[i]
                    # Only expose the lips where all neighboring links have
                    # been swept. The rest of the joint shares a single rim.
                    joined = ~opened[links].all(axis=1)
                    weight = (band * joined)[:, None, None]
                    coefficients[selected] += weight * (embedding @ q[shared] - coefficients[selected])
                    sealed = np.zeros(len(points), dtype=bool)
                    sealed[selected] = (band == 1.) & joined
                    holes = np.flatnonzero(cap & sealed[faces].all(axis=1)).tolist()
            if holes != self.previous_holes[i]:
                mesh.CreateHoleIndicesAttr().Set(holes)
                self.previous_holes[i] = holes
            vertices = coefficients[:, 0].astype(np.float32)
            if grasp is not None and grasp[0] == i:
                self._project_finger_contact(task, vertices, *grasp[1:])
            gradient = coefficients[:, 1:] / SPACING
            cofactor = np.cross(gradient[:, [1, 2, 0]], gradient[:, [2, 0, 1]])
            normals = np.einsum("fci,fcij->fcj", source_normals, cofactor[faces])
            normals /= np.maximum(np.linalg.norm(normals, axis=2, keepdims=True), 1.0e-12)
            with Sdf.ChangeBlock():
                mesh.MakeVisible()
                mesh.CreatePointsAttr().Set(Vt.Vec3fArray.FromNumpy(vertices))
                mesh.CreateNormalsAttr().Set(
                    Vt.Vec3fArray.FromNumpy(normals.reshape(-1, 3).astype(np.float32))
                )
                mesh.CreateExtentAttr().Set(
                    Vt.Vec3fArray.FromNumpy(np.array([vertices.min(0), vertices.max(0)]))
                )
