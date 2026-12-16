"""Compact scene descriptions and self-contained rigid Gaussian sequences."""

from dataclasses import dataclass

import numpy as np

from .appearance import Cloud
from .geometry import camera_matrices, rotation
from .splat import _project

_FIELDS = ("means", "covariances", "colors", "opacities")


def _extent(covariances):
    # Two standard deviations match the proxy boundary in sparse_cloud.
    return 2 * np.sqrt(np.diagonal(covariances, axis1=1, axis2=2))


def _bbox(cloud, obj, view, K, size):
    pose = np.eye(4)
    pose[:3, :3] = rotation(obj.rotation)
    pose[:3, 3] = obj.position
    ids, uv, cov = _project(cloud.means, cloud.covariances, view @ pose, K)
    uv += 0.5  # Move from integer pixel centers to image-edge coordinates.
    extent = _extent(cov)
    lo = np.maximum(uv - extent, 0)
    hi = np.minimum(uv + extent, size)
    visible = (cloud.opacities[ids] > 0) & (hi > lo).all(axis=1)
    if not visible.any():
        return None
    low = np.floor(lo[visible].min(0) * 1000 / size)
    high = np.ceil(hi[visible].max(0) * 1000 / size)
    return np.concatenate((low, high)).astype(int).tolist()


def describe(scene, clouds) -> dict[str, dict]:
    """Summarize object-local splats and initial projected boxes before occlusion."""
    view, K = camera_matrices(scene)
    result = {}
    for obj, cloud in zip(scene.objects, clouds, strict=True):
        extent = _extent(cloud.covariances)
        bounds = [(cloud.means - extent).min(0), (cloud.means + extent).max(0)]
        result[obj.id] = {
            "count": len(cloud.means),
            "local_bounds_m": np.round(bounds, 6).tolist(),
            "mean_rgb": cloud.colors.mean(0).round(6).tolist(),
            "bbox_2d": _bbox(cloud, obj, view, K, (scene.width, scene.height)),
        }
    return result


def _combine(clouds):
    return {key: np.concatenate([getattr(c, key) for c in clouds]) for key in _FIELDS}


def save_dynamic(path, scene, clouds, trajectory) -> None:
    """Store raw local attributes once, plus world translations and xyzw rotations."""
    ids = [obj.id for obj in scene.objects]
    shape = (scene.frames, len(ids))
    if (len(clouds) != len(ids) or trajectory.positions.shape != (*shape, 3)
            or trajectory.rotations.shape != (*shape, 4)):
        raise ValueError("clouds and trajectory must match the scene objects and frames")
    offsets = np.cumsum([0] + [len(c.means) for c in clouds])
    np.savez_compressed(path, allow_pickle=False, ids=ids, fps=scene.fps, offsets=offsets,
                        positions=trajectory.positions, rotations=trajectory.rotations,
                        **_combine(clouds))


@dataclass
class DynamicGaussians:
    ids: tuple[str, ...]
    fps: int
    positions: np.ndarray
    rotations: np.ndarray
    clouds: tuple[Cloud, ...]

    def frame(self, index, object_id=None) -> Cloud:
        """World-space splats for one object or the entire scene, without lighting."""
        def world(i):
            return self.clouds[i].transform(self.positions[index, i],
                                            rotation(self.rotations[index, i]))

        if object_id is not None:
            return world(self.ids.index(object_id))
        return Cloud(**_combine([world(i) for i in range(len(self.ids))]))


def load_dynamic(path) -> DynamicGaussians:
    """Load a sequence without the original scene, assets or physics engine."""
    with np.load(path, allow_pickle=False) as data:
        ids = tuple(data["ids"].tolist())
        offsets = data["offsets"]
        arrays = [data[key] for key in _FIELDS]
        if (offsets.shape != (len(ids) + 1,) or offsets[0] != 0 or np.any(np.diff(offsets) <= 0)
                or any(len(a) != offsets[-1] for a in arrays)):
            raise ValueError("invalid Gaussian offsets")
        clouds = tuple(Cloud(*(a[start:end] for a in arrays))
                       for start, end in zip(offsets, offsets[1:]))
        return DynamicGaussians(ids, int(data["fps"]), data["positions"], data["rotations"], clouds)
