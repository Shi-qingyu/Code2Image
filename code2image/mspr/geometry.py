"""Bounded analysis of SAM 3D Gaussian assets in body-local metres."""

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

# Only these operations and parameters can cross the planner boundary.
TOOLS = {
    "inspect_asset": (),
    "render_multiview": (),
    "estimate_dimensions": (),
    "fit_primitive": ("primitive",),
    "extract_centerline": ("count",),
    "compute_convex_hull": (),
    "convex_decomposition": ("parts",),
    "generate_shell": ("thickness_m",),
    "sample_particles": ("count",),
}
PRIMITIVES = ("box", "sphere", "cylinder", "capsule", "ellipsoid")


def _count(n, low, high):
    if type(n) is not int or not low <= n <= high:
        raise ValueError(f"Expected an integer in [{low}, {high}]")
    return n


def _limits(points):
    # Ignore isolated splats far from the reconstruction.
    if len(points) < 200:
        return points.min(0), points.max(0)
    return np.quantile(points, [.005, .995], axis=0)


def oriented_bounds(points, right=(1., 0., 0.)):
    """Return centre, full lengths and orthonormal axes (rows, longest first).

    Positive length points toward screen right and positive thickness toward
    local +Z. Transform a local point by (point - center) @ axes.T.
    """
    xyz = np.asarray(points, dtype=float)
    mean = xyz.mean(0)
    centered = xyz - mean
    _, basis = np.linalg.eigh(centered.T @ centered)
    lo, hi = _limits(centered @ basis)
    order = np.argsort(hi - lo)[::-1]
    center = mean + basis @ ((lo + hi) / 2)
    size = (hi - lo)[order]
    if size[0] <= 0:
        raise ValueError("Degenerate point cloud")
    axes = basis.T[order]
    if axes[0] @ right < 0:
        axes[0] *= -1
    if axes[2, 2] < 0:
        axes[2] *= -1
    axes[1] = np.cross(axes[2], axes[0])
    return center, size, axes


def _fit(local, size, axes, primitive):
    """Fit full dimensions and report a surface residual for comparison."""
    if primitive not in PRIMITIVES or np.any(size <= 0):
        raise ValueError(f"Use a 3D cloud and one of {PRIMITIVES}")
    if primitive == "sphere":
        distance = np.linalg.norm(local, axis=1)
        radius = np.median(distance)
        size = np.repeat(2 * radius, 3)
        residual = distance - radius
    elif primitive in ("cylinder", "capsule"):
        # A disk and a long rod have different symmetry axes.
        along = 0
        if primitive == "cylinder" and size[0] / size[1] < size[1] / size[2]:
            along = 2
        axes = np.roll(axes, 2 - along, axis=0)
        x, y, z = np.roll(local, 2 - along, axis=1).T
        radial, half = np.hypot(x, y), size[along] / 2
        radius = np.quantile(radial, .98)
        if primitive == "capsule":
            if radius >= half:
                raise ValueError("Capsule requires length greater than diameter")
            residual = np.hypot(radial, np.maximum(abs(z) - (half - radius), 0)) - radius
        else:
            residual = np.maximum(radial - radius, abs(z) - half)
        size = np.array([2 * radius, 2 * radius, 2 * half])
    elif primitive == "box":
        residual = np.max(abs(local) - size / 2, axis=1)
    else:
        scaled = np.linalg.norm(local / (size / 2), axis=1)
        residual = np.linalg.norm(local, axis=1) * (1 - 1 / np.maximum(scaled, 1e-12))
    return dict(primitive=primitive, size_m=size.tolist(), axes=axes.tolist(),
                median_surface_error_m=float(np.median(abs(residual))))


def _centerline(local, center, size, axes, count):
    """Cross-section midpoints along the long axis. Interpolate missing bins."""
    count = _count(count, 2, 32)
    x = np.linspace(-size[0] / 2, size[0] / 2, count)
    bins = np.searchsorted((x[:-1] + x[1:]) / 2, local[:, 0])
    used = np.unique(bins)
    yz = np.array([np.mean(_limits(local[bins == i, 1:]), axis=0) for i in used])
    line = np.column_stack([x, *(np.interp(x, x[used], col) for col in yz.T)])
    points = line @ axes + center
    return dict(points_m=points.tolist(), interpolated=count - len(used),
                length_m=float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum()))


def _hulls(points, axial, parts):
    """Exact hulls of sampled points in disjoint longitudinal slabs."""
    try:
        from scipy.spatial import ConvexHull, QhullError
    except ImportError as exc:
        raise ValueError("Convex hull tools require scipy in the planning environment") from exc
    pieces = []
    for ids in np.array_split(np.argsort(axial), parts):
        if len(ids) < 4:
            raise ValueError("Too few points for a 3D hull")
        p = points[ids]
        try:
            hull = ConvexHull(p)
        except QhullError as exc:
            raise ValueError("Degenerate hull slice, try fewer parts") from exc
        pieces.append(dict(vertices=len(hull.vertices), faces=len(hull.simplices),
                           area_m2=float(hull.area), volume_m3=float(hull.volume),
                           bounds_m=[p.min(0).tolist(), p.max(0).tolist()]))
    return dict(method="longitudinal slices" if parts > 1 else "convex hull",
                parts=pieces, volume_m3=sum(p["volume_m3"] for p in pieces))


def _shell(xyz, thickness):
    """An open-top box in the body frame, irrespective of PCA axis ordering."""
    lo, hi = _limits(xyz)
    size = hi - lo
    if thickness is None:
        thickness = float(.05 * min(size))
    if type(thickness) not in (int, float) or not 0 < thickness < min(size) / 2:
        raise ValueError("Shell thickness must be positive and less than half the shortest side")
    inner = size - np.array([2, 2, 1]) * thickness
    return dict(shape="open_box", opening="+Z", thickness_m=thickness,
                center_m=((hi + lo) / 2).tolist(), size_m=size.tolist(),
                inner_size_m=inner.tolist(), capacity_m3=float(inner.prod()))


def _render(path, xyz, rgb):
    """Four orthographic views. The nearest sample wins each pixel."""
    side = 320
    image = Image.new("RGB", (2 * side, 2 * side), "#f2f4f7")
    draw = ImageDraw.Draw(image)
    for i, (label, right, up) in enumerate([
        ("Top  X / Y", [1, 0, 0], [0, 1, 0]),
        ("Front  X / Z", [1, 0, 0], [0, 0, 1]),
        ("Side  Y / Z", [0, 1, 0], [0, 0, 1]),
        ("Oblique", [1, 1, 0], [-1, 1, 2]),
    ]):
        u = right / np.linalg.norm(right)
        v = up / np.linalg.norm(up)
        xy = xyz @ np.stack([u, -v]).T
        lo, hi = _limits(xy)
        scale = (side - 50) / max(float(max(hi - lo)), 1e-9)
        px = np.rint((xy - (lo + hi) / 2) * scale + side / 2).astype(int)
        depth = xyz @ np.cross(u, v)
        order = depth.argsort()
        x, y = px[order].clip(1, side - 2).T
        # Sorted indices give a small depth buffer for 3x3 point splats.
        nearest = np.full((side, side), -1, dtype=np.int32)
        rank = np.arange(len(order))
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                np.maximum.at(nearest, (y + dy, x + dx), rank)
        tile = np.full((side, side, 3), [242, 244, 247], dtype=np.uint8)
        hit = nearest >= 0
        tile[hit] = rgb[order[nearest[hit]]]
        left, top = (i % 2) * side, (i // 2) * side
        image.paste(Image.fromarray(tile), (left, top))
        draw.text((left + 10, top + 6), label, fill="#16283b")
    image.save(path)


class Geometry:
    """Read only manifest-listed input assets and write fixed-name previews."""

    def __init__(self, source: Path, out: Path):
        self.source = Path(source).resolve()
        self.out = Path(out)
        scene = json.loads((self.source / "scene_assets.json").read_text(encoding="utf-8"))
        self.scene = scene
        self.right = np.asarray(scene.get("view", np.eye(4)), dtype=float)[0, :3]
        self.objects = {obj["id"]: obj for obj in scene["objects"]}
        if len(self.objects) != len(scene["objects"]):
            raise ValueError("Duplicate scene object ID")
        self._cache = {}

    def cloud(self, object_id):
        """Opacity-filtered Gaussian centres (m) and colours (uint8 RGB)."""
        if not isinstance(object_id, str) or object_id not in self.objects:
            raise ValueError("Unknown scene object ID")
        if object_id in self._cache:
            return self._cache[object_id]
        obj = self.objects[object_id]
        if not obj.get("asset"):
            raise ValueError("Object has no SAM 3D Gaussian asset")
        path = (self.source / obj["asset"]).resolve()
        if not path.is_relative_to(self.source) or path.suffix != ".npz":
            raise ValueError("Expected a local NPZ asset")
        with np.load(path, allow_pickle=False) as data:
            means, colors = data["means"], data["colors"]
            alpha = data["opacities"].reshape(-1)
        if means.shape != (len(alpha), 3) or colors.shape != means.shape:
            raise ValueError("Expected matching Nx3 points, colours and N opacities")
        ids = np.flatnonzero(alpha > .25)
        if len(ids) < 4:
            raise ValueError("Too few visible SAM 3D samples")
        if len(ids) > 120000:
            ids = np.random.default_rng(0).choice(ids, 120000, replace=False)
        xyz = means[ids] * np.asarray(obj.get("asset_scale", [1., 1., 1.]), dtype=float)
        if not (np.isfinite(xyz).all() and np.isfinite(colors[ids]).all()):
            raise ValueError("Non-finite SAM 3D sample")
        rgb = np.rint(colors[ids].clip(0, 1) * 255).astype(np.uint8)
        self._cache[object_id] = xyz, rgb
        return xyz, rgb

    def call(self, name, object_id, **kwargs):
        if not isinstance(name, str) or name not in TOOLS or kwargs.keys() - set(TOOLS[name]):
            raise ValueError("Unknown geometry tool or parameter")
        xyz, rgb = self.cloud(object_id)
        result = dict(object_id=object_id)
        if name == "inspect_asset":
            result.update(samples=len(xyz), bounds_m=[xyz.min(0).tolist(), xyz.max(0).tolist()],
                          mean_rgb=np.rint(rgb.mean(0)).astype(int).tolist())
        elif name == "render_multiview":
            self.out.mkdir(parents=True, exist_ok=True)
            filename = f"views_{list(self.objects).index(object_id):03d}.png"
            _render(self.out / filename, xyz, rgb)
            result.update(image=filename)
        elif name == "sample_particles":
            n = min(len(xyz), _count(kwargs.get("count", 64), 1, 256))
            ids = np.random.default_rng(0).choice(len(xyz), n, replace=False)
            result.update(method="Gaussian center samples", count=n, points_m=xyz[ids].tolist())
        elif name == "generate_shell":
            result.update(_shell(xyz, kwargs.get("thickness_m")))
        else:
            center, size, axes = oriented_bounds(xyz, self.right)
            local = (xyz - center) @ axes.T
            if name == "estimate_dimensions":
                result.update(center_m=center.tolist(), size_m=size.tolist(), axes=axes.tolist())
            elif name == "fit_primitive":
                result.update(center_m=center.tolist(),
                              **_fit(local, size, axes, kwargs.get("primitive", "box")))
            elif name == "extract_centerline":
                result.update(_centerline(local, center, size, axes, kwargs.get("count", 8)))
            elif name in ("compute_convex_hull", "convex_decomposition"):
                parts = 1 if name == "compute_convex_hull" else _count(kwargs.get("parts", 2), 2, 8)
                result.update(_hulls(xyz, local[:, 0], parts))
        return result
