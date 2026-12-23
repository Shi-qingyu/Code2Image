"""Pixel-center visibility and camera-space depth for spheres and oriented boxes."""

from itertools import product

import numpy as np


_CORNERS = np.array(list(product((-1, 1), repeat=3)))


def _sphere(rays, center, radius):
    # Rays have camera Z = 1, so their intersection parameter is axial depth.
    a = (rays * rays).sum(axis=-1)
    b = rays @ center
    d = b*b - a * (center @ center - radius*radius)
    return np.where(d >= 0, (b - np.sqrt(np.maximum(d, 0))) / a, np.inf)


def _box(rays, center, rotation, half):
    # Intersect three pairs of parallel slabs in the box's local frame.
    direction = rays @ rotation
    offset = center @ rotation
    parallel = np.abs(direction) < 1e-12
    inv = np.divide(1., direction, out=np.zeros_like(direction), where=~parallel)
    a, b = (offset - half) * inv, (offset + half) * inv
    enter = np.where(parallel, -np.inf, np.minimum(a, b)).max(axis=-1)
    leave = np.where(parallel, np.inf, np.maximum(a, b)).min(axis=-1)
    outside = (parallel & (np.abs(offset) > half)).any(axis=-1)
    return np.where(outside | (enter > leave), np.inf, enter)


class Geometry:
    """One fixed OpenCV camera. Label zero denotes the background, including the table."""

    def __init__(self, world):
        self.K = np.asarray(world["K"])
        view = np.asarray(world["view"])
        y, x = np.indices((world["height"], world["width"]))
        self.rays = np.stack((x, y, np.ones_like(x)), axis=-1) @ np.linalg.inv(self.K).T
        self.objects = [obj for obj in world["objects"] if obj["shape"] != "plane"]
        self.tracked = set(world.get("tracked", [o["id"] for o in self.objects if o["shape"] == "sphere"]))
        if self.tracked - {o["id"] for o in self.objects}:
            raise ValueError("Tracked geometry missing from foreground objects")
        self.poses = []
        self.near, self.far = np.inf, -np.inf
        for obj in self.objects:
            centers = np.array(obj["positions"]) @ view[:3, :3].T + view[:3, 3]
            half = np.asarray(obj["size"]) / 2
            if obj["shape"] == "sphere":
                rotations = None
                extent = half[0]
            elif obj["shape"] == "box":
                rotations = view[:3, :3] @ np.array(obj["rotations"])
                extent = np.abs(rotations[:, 2]) @ half
            else:
                raise ValueError(f"Unsupported geometry: {obj['shape']}")
            self.near = min(self.near, (centers[:, 2] - extent).min())
            self.far = max(self.far, (centers[:, 2] + extent).max())
            self.poses.append((centers, rotations, half))
        if self.near <= 0 or self.far <= self.near:
            raise ValueError("Expected foreground objects in front of the camera")

    def project(self, index):
        """Return object labels, nearest camera Z in metres and isolated tracked pixel counts."""
        h, w = self.rays.shape[:2]
        labels = np.zeros((h, w), np.int32)
        depth = np.full((h, w), np.inf)
        areas = {}
        for label, (centers, rotations, half) in enumerate(self.poses, 1):
            center = centers[index]
            # Restrict ray tests to the projected bounds of each solid.
            corners = _CORNERS * half
            if rotations is not None:
                corners = corners @ rotations[index].T
            p = (corners + center) @ self.K.T
            xy = p[:, :2] / p[:, 2:]
            x0, y0 = np.clip(np.floor(xy.min(0)), 0, [w, h]).astype(int)
            x1, y1 = np.clip(np.ceil(xy.max(0)) + 1, 0, [w, h]).astype(int)
            roi = np.s_[y0:y1, x0:x1]
            if rotations is None:
                z = _sphere(self.rays[roi], center, half[0])
            else:
                z = _box(self.rays[roi], center, rotations[index], half)
            if self.objects[label - 1]["id"] in self.tracked:
                areas[label] = np.isfinite(z).sum()
            visible = z < depth[roi]
            labels[roi][visible] = label
            depth[roi][visible] = z[visible]
        return labels, depth, areas


def visible_fractions(world) -> dict[str, np.ndarray]:
    """Visible fraction of each tracked in-frame silhouette. By default, track all spheres."""
    geometry = Geometry(world)
    result = {name: np.zeros(world["frames"]) for name in sorted(geometry.tracked)}
    for frame in range(world["frames"]):
        labels, _, areas = geometry.project(frame)
        counts = np.bincount(labels.ravel(), minlength=len(geometry.objects) + 1)
        for label, total in areas.items():
            result[geometry.objects[label - 1]["id"]][frame] = counts[label] / total if total else 0.
    return result


def boundary_probes(world):
    """Pairs of samples straddling the visible edges of each solid, including tilted boxes."""
    geometry = Geometry(world)
    probes = {obj["id"]: [] for obj in geometry.objects}
    for i in range(world["frames"]):
        labels, _, _ = geometry.project(i)
        # Step approximately two pixels to either side of the projected edge.
        edges = []
        for axis in (0, 1):
            ij = np.argwhere(np.diff(labels, axis=axis) != 0)
            step = np.eye(2, dtype=int)[axis]
            edges.append(np.stack((ij - step, ij + 2*step)))
        points = np.concatenate(edges, axis=1).clip([0, 0], np.subtract(labels.shape, 1))
        a, b = labels[points[..., 0], points[..., 1]]
        for label, obj in enumerate(geometry.objects, 1):
            keep = (a == label) ^ (b == label)
            probes[obj["id"]].append(points[:, keep, ::-1])
    return probes
