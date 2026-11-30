"""Reproducible, connected stain clusters projected onto a triangle surface."""

import numpy as np


class SurfaceProjector:
    def __init__(self, vertices, faces):
        self.tri = np.asarray(vertices)[np.asarray(faces)]
        self.a = self.tri[:, 1, :2] - self.tri[:, 0, :2]
        self.b = self.tri[:, 2, :2] - self.tri[:, 0, :2]
        self.det = self.a[:, 0] * self.b[:, 1] - self.a[:, 1] * self.b[:, 0]

    def sample(self, x, y):
        good = abs(self.det) > 1e-12
        delta = np.array([x, y]) - self.tri[:, 0, :2]
        uv = np.zeros((len(self.tri), 2))
        uv[good, 0] = (
            delta[good, 0] * self.b[good, 1] - delta[good, 1] * self.b[good, 0]
        ) / self.det[good]
        uv[good, 1] = (
            self.a[good, 0] * delta[good, 1] - self.a[good, 1] * delta[good, 0]
        ) / self.det[good]
        valid = good & (uv.min(1) >= -1e-6) & (uv.sum(1) <= 1 + 1e-6)
        height = (
            self.tri[:, 0, 2]
            + uv[:, 0] * (self.tri[:, 1, 2] - self.tri[:, 0, 2])
            + uv[:, 1] * (self.tri[:, 2, 2] - self.tri[:, 0, 2])
        )
        if not valid.any():
            raise ValueError("Stain projection missed bowl")
        k = int(np.argmax(np.where(valid, height, -np.inf)))
        normal = np.cross(
            self.tri[k, 1] - self.tri[k, 0], self.tri[k, 2] - self.tri[k, 0]
        )
        normal /= np.linalg.norm(normal)
        if normal[2] < 0:
            normal = -normal
        return np.array([x, y, height[k]]), normal

    def visible_from(self, eye, points):
        """Check actual bowl-mesh line of sight, excluding the target endpoint."""
        eye = np.asarray(eye)
        visible = []
        e1 = self.tri[:, 1] - self.tri[:, 0]
        e2 = self.tri[:, 2] - self.tri[:, 0]
        for point in points:
            direction = eye - point
            h = np.cross(direction, e2)
            det = np.einsum("ij,ij->i", e1, h)
            good = np.abs(det) > 1e-12
            inv = np.zeros_like(det)
            inv[good] = 1 / det[good]
            delta = point - self.tri[:, 0]
            u = inv * np.einsum("ij,ij->i", delta, h)
            q = np.cross(delta, e1)
            v = inv * (q @ direction)
            t = inv * np.einsum("ij,ij->i", e2, q)
            blocked = (
                good & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-5) & (t < 1 - 1e-5)
            )
            visible.append(not blocked.any())
        return np.asarray(visible)


def make_stain(
    projector, seed=0, region="bottom", count=55, center_xy=None, size_scale=1.0
):
    rng = np.random.default_rng(seed)
    angle = rng.uniform(-2.0, -1.2) if region == "curve" else rng.uniform(-0.35, 0.35)
    radius = (
        rng.uniform(0.012, 0.02) if region == "bottom" else rng.uniform(0.050, 0.053)
    )
    center = (
        np.array([radius * np.cos(angle), radius * np.sin(angle)])
        if center_xy is None
        else np.asarray(center_xy, dtype=float)
    )
    centers = [center]
    radii = [0.007 * size_scale]
    # Each dot overlaps the core or a previous dot; all belong to one clump.
    for _ in range(count - 1):
        parent = int(rng.integers(len(centers)))
        r = rng.uniform(0.0012, 0.0048) * size_scale
        direction = rng.uniform(0, 2 * np.pi)
        offset = (
            0.55
            * (r + radii[parent])
            * rng.uniform(0.2, 1)
            * np.array([np.cos(direction), np.sin(direction)])
        )
        p = centers[parent] + offset
        if np.linalg.norm(p - center) > 0.009 * size_scale:
            p = center + 0.009 * size_scale * (p - center) / np.linalg.norm(p - center)
        centers.append(p)
        radii.append(r)
    positions = []
    normals = []
    patches = []
    for i, (c, r) in enumerate(zip(centers, radii)):
        point, n = projector.sample(*c)
        positions.append(point + n * 0.0002)
        normals.append(n)
        vertices = [point + n * (0.0002 + i * 0.000002)]
        for fraction in (0.33, 0.66, 1.0):
            for a in np.linspace(0, 2 * np.pi, 33)[:-1]:
                q, qn = projector.sample(
                    *(c + fraction * r * np.array([np.cos(a), np.sin(a)]))
                )
                vertices.append(q + qn * (0.0002 + i * 0.000002))
        patches.append(np.array(vertices))
    return dict(
        positions=np.array(positions),
        normals=np.array(normals),
        radii=np.array(radii),
        patches=np.array(patches),
        darkness=rng.uniform(0.25, 0.85, count),
        seed=seed,
        region=region,
    )


def make_stain_set(projector, seed=0, region="curve", spot_count=None):
    rng = np.random.default_rng(seed)
    if spot_count is None:
        spot_count = int(rng.integers(1, 4))
    if spot_count not in (1, 2, 3):
        raise ValueError("Use one to three stain clumps")
    if spot_count == 1:
        combined = make_stain(projector, seed, region)
        combined["spot_ids"] = np.zeros(len(combined["positions"]), dtype=np.int32)
        combined["spot_centres"] = combined["positions"].mean(0)[None]
        combined["spot_count"] = 1
        return combined
    if region == "curve":
        angles = np.linspace(-1.95, -1.15, spot_count) + rng.uniform(
            -0.035, 0.035, spot_count
        )
        radii = rng.uniform(0.052, 0.055, spot_count)
    else:
        angles = np.linspace(0, 2 * np.pi, spot_count, endpoint=False) + rng.uniform(
            -0.08, 0.08, spot_count
        )
        radii = np.full(spot_count, 0.017)
    # Reject centres whose conservative clump support disks could overlap.
    for _ in range(32):
        centres = np.c_[radii * np.cos(angles), radii * np.sin(angles)]
        distances = np.linalg.norm(
            centres[:, None] - centres[None, :], axis=-1
        ) + np.eye(spot_count)
        if distances.min() >= 2 * 0.0138 * 0.7 + 0.0005:
            break
        angles = np.linspace(-1.95, -1.15, spot_count) + rng.uniform(
            -0.035, 0.035, spot_count
        )
        radii = rng.uniform(0.052, 0.055, spot_count)
    else:
        angles = np.linspace(-1.95, -1.15, spot_count)
        radii = np.full(spot_count, 0.055)
    clusters = [
        make_stain(
            projector,
            seed + 991 * i,
            region,
            center_xy=r * np.array([np.cos(a), np.sin(a)]),
            size_scale=0.7,
        )
        for i, (a, r) in enumerate(zip(angles, radii))
    ]
    keys = ("positions", "normals", "radii", "patches", "darkness")
    result = {key: np.concatenate([s[key] for s in clusters]) for key in keys}
    result.update(
        seed=seed,
        region=region,
        spot_count=spot_count,
        spot_ids=np.repeat(np.arange(spot_count, dtype=np.int32), 55),
        spot_centres=np.array([s["positions"].mean(0) for s in clusters]),
    )
    return result


def author_stain(stage, stain, root="/World/Stain"):
    from pxr import UsdGeom, UsdShade, Gf, Sdf, Vt

    attrs = []
    for i, points in enumerate(stain["patches"]):
        mesh = UsdGeom.Mesh.Define(stage, f"{root}/Dot_{i:03}")
        mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points.astype(np.float32)))
        from scipy.spatial import Delaunay

        faces = Delaunay(points[:, :2]).simplices
        mesh.CreateFaceVertexCountsAttr([3] * len(faces))
        mesh.CreateFaceVertexIndicesAttr(faces.ravel())
        mesh.CreateSubdivisionSchemeAttr("none")
        mesh.CreateDoubleSidedAttr(True)
        mat = UsdShade.Material.Define(stage, f"{root}/Materials/M_{i:03}")
        sh = UsdShade.Shader.Define(stage, str(mat.GetPath()) + "/RTX")
        sh.SetSourceAsset(Sdf.AssetPath("OmniPBR.mdl"), "mdl")
        sh.SetSourceAssetSubIdentifier("OmniPBR", "mdl")
        shade = float(stain["darkness"][i])
        sh.CreateInput("diffuse_color_constant", Sdf.ValueTypeNames.Color3f).Set(
            Gf.Vec3f(0.20 * shade, 0.065 * shade, 0.022 * shade)
        )
        sh.CreateInput("reflection_roughness_constant", Sdf.ValueTypeNames.Float).Set(
            0.9
        )
        sh.CreateInput("enable_opacity", Sdf.ValueTypeNames.Bool).Set(True)
        opacity = sh.CreateInput("opacity_constant", Sdf.ValueTypeNames.Float)
        opacity.Set(1.0)
        sh.CreateOutput("out", Sdf.ValueTypeNames.Token)
        mat.CreateSurfaceOutput("mdl").ConnectToSource(sh.ConnectableAPI(), "out")
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
        attrs.append(
            (
                opacity,
                mesh.GetVisibilityAttr(),
                sh.GetInput("diffuse_color_constant"),
                np.array([0.20 * shade, 0.065 * shade, 0.022 * shade]),
            )
        )
    return attrs


def update_stain(attrs, opacity):
    from pxr import Gf

    bowl_color = np.array([0.82, 0.85, 0.87])
    for attributes, value in zip(attrs, opacity):
        attribute, visibility, color, initial_color = attributes
        value = float(value)
        display_strength = 0.50 + 0.50 * value
        attribute.Set(0.65 + 0.35 * value if value > 1e-6 else 0.0)
        visibility.Set("invisible" if value <= 1e-6 else "inherited")
        # Overlapping opaque circles otherwise keep a saturated dark core even
        # when each alpha drops. Intensity also blends dirt color toward the
        # bowl, so one physical cleaning event is visibly lighter as intended.
        blended = bowl_color + (initial_color - bowl_color) * display_strength
        color.Set(Gf.Vec3f(*(float(v) for v in blended)))


class ForceGatedInk:
    """One intensity decrement per physical press/release or genuine brush turn.

    A cell must actually be covered by a nonzero local contact load. Its event
    load is the peak *total sponge/bowl normal force* while it was covered.
    This is a synthetic stain rule, not an inferred local pressure field.
    """

    def __init__(
        self,
        positions,
        darkness,
        *,
        minimum_n=0.3,
        maximum_n=0.9,
        radius=0.006,
        release_s=0.08,
        spot_ids=None,
        max_per_spot=2,
    ):
        self.positions = np.asarray(positions)
        self.radius = radius
        self.release_s = release_s
        self.spot_ids = (
            np.zeros(len(positions), dtype=int)
            if spot_ids is None
            else np.asarray(spot_ids, dtype=int)
        )
        self.spot_count = int(self.spot_ids.max()) + 1
        self.max_per_spot = max_per_spot
        density = np.clip((0.85 - np.asarray(darkness)) / 0.60, 0, 1)
        self.threshold_n = minimum_n + (maximum_n - minimum_n) * density
        self.reset()

    def reset(self):
        count = len(self.positions)
        self.exposure = np.zeros(count)
        self.local_force_n = np.zeros(count)
        self.peak_force_n = np.zeros(count)
        self.press_peak_n = np.zeros(count)
        self.minimum_fade_force_ratio = np.inf
        self.spot_attempts = np.zeros(self.spot_count, dtype=int)
        self.active = False
        self.quiet_s = 0.0
        self.events = []
        self.press_total_peak_n = 0.0
        self.stroke_origin = None
        self.stroke_direction = None
        self.furthest = 0.0

    @property
    def opacity(self):
        return np.clip(1 - self.exposure, 0, 1)

    def _commit(self, reason):
        eligible = (self.press_peak_n >= self.threshold_n) & (self.exposure < 1.0)
        reduction = np.zeros(len(self.exposure))
        touched = []
        for spot in range(self.spot_count):
            mask = self.spot_ids == spot
            if np.any((self.press_peak_n[mask] > 0) & (self.exposure[mask] < 1.0)):
                if self.spot_attempts[spot] >= self.max_per_spot:
                    eligible[mask] = False
                else:
                    self.spot_attempts[spot] += 1
                    touched.append(spot)
        if eligible.any():
            ratio = self.press_peak_n[eligible] / self.threshold_n[eligible]
            reduction[eligible] = np.where(ratio >= 1.5, 1.0, 0.6)
            reduction = np.minimum(reduction, 1 - self.exposure)
            self.minimum_fade_force_ratio = min(
                self.minimum_fade_force_ratio, float(ratio.min())
            )
        self.exposure += reduction
        self.events.append(
            {
                "reason": reason,
                "touched_spot_ids": touched,
                "spot_attempts": self.spot_attempts.tolist(),
                "total_peak_force_n": self.press_total_peak_n,
                "peak_force_n": self.press_peak_n.tolist(),
                "reduction": reduction.tolist(),
                "remaining": self.opacity.tolist(),
            }
        )
        self.press_peak_n.fill(0)
        self.press_total_peak_n = 0.0

    def update(
        self,
        contacts,
        forces_n,
        dt,
        *,
        tool_position=None,
        surface_normal=None,
        separated=None,
    ):
        self.local_force_n.fill(0)
        forces_n = np.maximum(np.asarray(forces_n), 0)
        total = float(forces_n.sum())
        if len(contacts):
            distance = np.linalg.norm(
                self.positions[:, None] - np.asarray(contacts)[None], axis=-1
            )
            self.local_force_n = (distance <= self.radius) @ forces_n
        if not self.active and total >= 0.01:
            self.active = True
            self.press_peak_n.fill(0)
            self.quiet_s = 0.0
            self.press_total_peak_n = 0.0
            self.stroke_origin = (
                None
                if tool_position is None
                else np.array(tool_position, dtype=float).copy()
            )
            self.stroke_direction = None
            self.furthest = 0.0
        if not self.active:
            return
        self.press_total_peak_n = max(self.press_total_peak_n, total)
        covered = self.local_force_n > 1e-6
        # Small circles describe one coherent stain clump. A representative
        # contact must cover at least half of them before scoring that clump;
        # isolated tessellation samples are not independent cleaning tasks.
        for spot in range(self.spot_count):
            mask = self.spot_ids == spot
            if covered[mask].mean() >= 0.5:
                self.press_peak_n[mask] = np.maximum(self.press_peak_n[mask], total)
        self.peak_force_n = np.maximum(self.peak_force_n, self.press_peak_n)
        if separated is None:
            separated = len(contacts) == 0
        if total <= 0.003 and separated:
            self.quiet_s += dt
        else:
            self.quiet_s = 0.0
        if self.quiet_s >= self.release_s:
            self._commit("release")
            self.active = False
            self.stroke_origin = None
            return
        # A held press cannot re-arm from time or tiny jitter. A brush must
        # travel at least 12 mm tangentially and return 3 mm after its turn.
        if tool_position is not None and surface_normal is not None:
            position = np.asarray(tool_position, dtype=float)
            if self.stroke_origin is None:
                self.stroke_origin = position.copy()
            normal = np.asarray(surface_normal)
            normal = normal / np.linalg.norm(normal)
            delta = position - self.stroke_origin
            delta -= normal * np.dot(delta, normal)
            if self.stroke_direction is None and np.linalg.norm(delta) >= 0.004:
                self.stroke_direction = delta / np.linalg.norm(delta)
            if self.stroke_direction is not None:
                progress = float(np.dot(delta, self.stroke_direction))
                self.furthest = max(self.furthest, progress)
                if self.furthest >= 0.012 and progress < self.furthest - 0.003:
                    direction = -self.stroke_direction
                    self._commit("brush_reversal")
                    self.stroke_origin = position.copy()
                    self.stroke_direction = direction
                    self.furthest = 0.0
