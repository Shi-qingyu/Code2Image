"""Bind immutable SAM 3D Gaussian attributes to small local-frame motions."""

from dataclasses import dataclass

import numpy as np
from PIL import Image

from ..geometry import rotation
from .geometry import oriented_bounds


@dataclass
class Binding:
    cloud: dict
    rest: np.ndarray
    indices: np.ndarray
    weights: np.ndarray
    basis: np.ndarray
    origin: np.ndarray
    scale: float
    projected_colors: int = 0

    def pose(self, nodes):
        """Push centres and covariance through the same per-splat LBS affine map."""
        axes = self.basis
        rotations = axes.T @ np.stack([rotation(q) for q in nodes[:, 3:]]) @ axes
        world = self.origin + self.scale * (nodes[:, :3] @ axes)
        shift = world - np.einsum("nij,nj->ni", rotations, self.rest)
        # Identity rotations in the undeformed reference pose. A preloaded first
        # frame may differ from this pose, so do not use the first motion sample.
        if len(nodes) == 1:
            a = rotations[0]
            return dict(self.cloud, means=self.cloud["means"] @ a.T + shift[0],
                        covariances=a @ self.cloud["covariances"] @ a.T)
        a = np.einsum("nk,nkij->nij", self.weights, rotations[self.indices])
        b = np.einsum("nk,nki->ni", self.weights, shift[self.indices])
        means = np.einsum("nij,nj->ni", a, self.cloud["means"]) + b
        cov = a @ self.cloud["covariances"] @ a.transpose(0, 2, 1)
        return dict(self.cloud, means=means, covariances=cov)

    def save(self, path, motion):
        np.savez_compressed(path, **self.cloud, rest=self.rest, indices=self.indices,
                            weights=self.weights, basis=self.basis, origin=self.origin,
                            scale=self.scale, motion=motion, projected_colors=self.projected_colors)


def load_binding(path):
    """Reconstruct any posed frame without access to the source scene or the LLM."""
    with np.load(path, allow_pickle=False) as data:
        fields = ("means", "covariances", "colors", "opacities")
        binding = Binding({k: data[k] for k in fields}, data["rest"], data["indices"],
                          data["weights"], data["basis"], data["origin"], float(data["scale"]),
                          int(data.get("projected_colors", 0)))
        return binding, data["motion"]


def _cloud(geometry, name):
    geometry.cloud(name)  # validates path and manifest ID before accessing all splats
    obj = geometry.objects[name]
    with np.load(geometry.source / obj["asset"], allow_pickle=False) as a:
        scale = np.broadcast_to(obj.get("asset_scale", 1.), (3,))
        cov = a["covariances"] * np.outer(scale, scale)
        means = a["means"] * scale
        cloud = dict(means=means, covariances=cov, colors=a["colors"], opacities=a["opacities"])
    if cov.shape != (len(means), 3, 3) or not all(np.isfinite(v).all() for v in cloud.values()):
        raise ValueError("Invalid Gaussian attributes")
    return cloud


def _project_colors(geometry, name, cloud):
    """Sample the registered source view once, only within the visible object mask."""
    scene = geometry.scene
    obj = geometry.objects[name]
    if "keyframe" not in obj or "source_K" not in scene:
        return 0
    filename = f"{obj['keyframe']:05d}.png"
    mask_path = geometry.source / "masks" / name / filename
    frame = geometry.source / "frames" / filename
    if not mask_path.is_file() or not frame.is_file():
        return 0
    with Image.open(mask_path) as mask, Image.open(frame) as source:
        visible = np.array(mask.convert("L")) > 0
        rgb = np.array(source.convert("RGB"))
    view = np.asarray(scene["view"])
    cam = (cloud["means"] + obj["position"]) @ view[:3, :3].T + view[:3, 3]
    projected = cam @ np.asarray(scene["source_K"]).T
    x, y = np.rint(projected[:, :2] / np.maximum(projected[:, 2:], 1e-6)).astype(int).T
    h, w = visible.shape
    ids = np.flatnonzero((cam[:, 2] > 0) & (x >= 0) & (x < w) & (y >= 0) & (y < h))
    ids = ids[visible[y[ids], x[ids]]]
    depth = np.full((h, w), np.inf)
    np.minimum.at(depth, (y[ids], x[ids]), cam[ids, 2])
    # Exclude back layers. Keep the SAM colors on disoccluded surfaces.
    sigma = np.sqrt(np.maximum(0., view[2, :3] @ cloud["covariances"][ids] @ view[2, :3]))
    ids = ids[cam[ids, 2] <= depth[y[ids], x[ids]] + 2 * sigma]
    cloud["colors"][ids] = rgb[y[ids], x[ids]] / 255.
    return len(ids)


def bind_visual_asset(plan, geometry, *, source_colors=False):
    """Use the registered longest axis, increasing toward screen right, as beam X."""
    bindings = {}
    # Parents first even if the planner described the child first.
    for spec in sorted(plan["objects"], key=lambda s: s["physical_proxy"]["type"] == "attached_mass"):
        name, proxy = spec["object_id"], spec["physical_proxy"]
        original = spec.get("clone_from", name)
        obj = geometry.objects[original]
        cloud = _cloud(geometry, original)
        sampled = _project_colors(geometry, original, cloud) if source_colors else 0
        xyz = cloud["means"]
        count = len(xyz)
        basis, scale = np.eye(3), 1.
        origin = np.array(proxy.get("position_m", obj["position"]), dtype=float)
        indices = np.zeros((count, 1), dtype=int)
        weights = np.ones((count, 1))
        if proxy["type"] == "elastic_beam":
            shape = proxy["geometry"]
            center, size, basis = oriented_bounds(geometry.cloud(original)[0], geometry.right)
            origin += center - .5 * size[0] * basis[0]
            scale = float(size[0] / shape["length"])
            n = shape["segments"]
            rest = origin + np.linspace(0., size[0], n+1)[:, None] * basis[0]
            cloud["means"] = xyz + obj["position"]
            u = ((cloud["means"] - origin) @ basis[0] / size[0]).clip(0, 1) * n
            left = np.minimum(u.astype(int), n-1)
            indices = np.column_stack([left, left + 1])
            weights = np.column_stack([1 - (u-left), u-left])
        elif proxy["type"] == "attached_mass":
            parent = bindings[proxy["parent"]]
            basis, scale, origin = parent.basis, parent.scale, parent.origin
            rest = (origin + proxy["u"] * (parent.rest[-1] - origin))[None]
            # offset_m is a visual offset in registered scene metres. Keep the
            # prototype's scale and material even if proxy length is a prior.
            cloud["means"] = xyz + rest + np.asarray(proxy["offset_m"]) @ basis
        else:
            rest = origin[None]
            cloud["means"] = xyz + origin
        bindings[name] = Binding(cloud, rest, indices, weights, basis, origin, scale, sampled)
    return bindings
