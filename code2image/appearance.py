"""Bind sparse or dense object-local Gaussian clouds to a single rigid pose."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .geometry import rotation, shade, texture


@dataclass
class Cloud:
    means: np.ndarray
    covariances: np.ndarray
    colors: np.ndarray
    opacities: np.ndarray
    normals: np.ndarray | None = None  # Only procedural surfaces need lighting.

    def transform(self, position, R):
        return Cloud(self.means @ R.T + position, R @ self.covariances @ R.T,
                     self.colors, self.opacities,
                     None if self.normals is None else self.normals @ R.T)

    def arrays(self, occluders):
        colors = self.colors if self.normals is None else shade(
            self.colors, self.normals, self.means, occluders)
        return self.means, self.covariances, colors, self.opacities

    @classmethod
    def load(cls, path: Path):
        """Load object-local 3DGS data with linear scales already baked into Σ."""
        with np.load(path, allow_pickle=False) as data:
            shapes = {"means": (3,), "covariances": (3, 3), "colors": (3,), "opacities": ()}
            arrays = {}
            for key, tail in shapes.items():
                if key not in data:
                    raise ValueError(f"{path}: missing {key}")
                values = np.asarray(data[key], dtype=float)
                if values.ndim != len(tail) + 1 or values.shape[1:] != tail or not np.isfinite(values).all():
                    raise ValueError(f"{path}: invalid {key}, expected finite (N, {tail})")
                arrays[key] = values
        if not len(arrays["means"]) or len({len(v) for v in arrays.values()}) != 1:
            raise ValueError(f"{path}: inconsistent or empty arrays")
        for key in ("opacities", "colors"):
            if arrays[key].min() < 0 or arrays[key].max() > 1:
                raise ValueError(f"{path}: {key} outside [0, 1]")
        cov = arrays["covariances"]
        if not np.allclose(cov, cov.transpose(0, 2, 1)) or np.linalg.eigvalsh(cov).min() <= 0:
            raise ValueError(f"{path}: covariances must be symmetric positive definite")
        return cls(**arrays)


def sparse_cloud(obj):
    cov = []
    for g in obj.gaussians:
        R = rotation(g.rotation)
        # Place the proxy boundary at two standard deviations.
        cov.append(R @ np.diag((np.array(g.scale) / 2)**2) @ R.T)
    return Cloud(np.array([g.position for g in obj.gaussians]), np.array(cov),
                 np.array([g.color for g in obj.gaussians]),
                 np.array([g.opacity for g in obj.gaussians]))


def _sphere(radius, count, phase):
    # Equal-area Fibonacci samples. Flatten the normal axis of each Gaussian.
    i = np.arange(count)
    z = 1 - 2 * (i + 0.5) / count
    a = np.pi * (3 - np.sqrt(5)) * i + phase
    rho = np.sqrt(1 - z*z)
    n = np.column_stack((rho*np.cos(a), rho*np.sin(a), z))
    spacing = radius * np.sqrt(4 * np.pi / count)
    nn = n[:, :, None] * n[:, None, :]
    cov = spacing**2 * (0.92**2 * (np.eye(3) - nn) + 0.24**2 * nn)
    return radius*n, cov, n


def _box(scale, count):
    # Distribute samples by face area, with a separate tangent width per axis.
    size = 2 * np.array(scale)
    spacing = np.sqrt(2 * (size @ np.roll(size, 1)) / count)
    steps = np.clip(np.rint(size / spacing), 1, count).astype(int)
    means, cov, normals = [], [], []
    for axis in range(3):
        grid = steps.copy()
        grid[axis] = 1
        points = ((np.indices(grid).reshape(3, -1).T + 0.5) / grid - 0.5) * size
        sigma = 0.97 * size / steps
        sigma[axis] = 0.22 * sigma.min()
        for sign in (-1, 1):
            normal = np.eye(3)[axis] * sign
            means.append(points + normal * scale[axis])
            cov.append(np.broadcast_to(np.diag(sigma**2), (len(points), 3, 3)))
            normals.append(np.broadcast_to(normal, points.shape))
    return np.concatenate(means), np.concatenate(cov), np.concatenate(normals)


def dense_cloud(obj, samples, rng):
    """Procedural substitute for a segmented reconstruction, sampled just once."""
    parts = []
    areas = [4*np.pi*g.scale[0]**2 if g.shape == "sphere"
             else 8*np.dot(g.scale, np.roll(g.scale, 1)) for g in obj.gaussians]
    for g, area in zip(obj.gaussians, areas):
        count = max(32, round(samples * area / max(areas)))
        if g.shape == "sphere":
            points, cov, normals = _sphere(g.scale[0], count, rng.uniform(0, 2*np.pi))
        else:
            points, cov, normals = _box(g.scale, count)
        colors = texture(normals, g.color, g.texture)
        part = Cloud(points, cov, colors, np.full(len(points), g.opacity), normals)
        parts.append(part.transform(g.position, rotation(g.rotation)))
    return Cloud(*(np.concatenate([getattr(p, key) for p in parts])
                   for key in ("means", "covariances", "colors", "opacities", "normals")))


def world_arrays(clouds, positions, rotations, occluders=()):
    """Combine before depth sorting to preserve inter-object occlusion."""
    transformed = [cloud.transform(p, rotation(q)).arrays(occluders)
                   for cloud, p, q in zip(clouds, positions, rotations, strict=True)]
    return tuple(np.concatenate(items) for items in zip(*transformed))
