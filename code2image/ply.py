"""Read object-local 3DGS PLY assets in meters, using only the DC color term."""

import numpy as np
from plyfile import PlyData, PlyParseError

from .appearance import Cloud
from .geometry import rotation


def load_ply(path) -> Cloud:
    try:
        vertices = PlyData.read(str(path))["vertex"].data
    except (PlyParseError, KeyError, ValueError) as exc:
        raise ValueError(f"{path}: invalid PLY or missing vertex element ({exc})") from exc
    if not len(vertices):
        raise ValueError(f"{path}: empty vertex element")

    def columns(*names):
        for name in names:
            if name not in vertices.dtype.names:
                raise ValueError(f"{path}: missing 3DGS property {name}")
            values = vertices[name]
            if values.dtype.kind not in "fiu" or not np.isfinite(values).all():
                raise ValueError(f"{path}: expected finite scalars for {name}")
        return np.column_stack([vertices[name] for name in names]).astype(float)

    means = columns("x", "y", "z")
    dc = columns("f_dc_0", "f_dc_1", "f_dc_2")
    colors = np.clip(0.5 + dc / np.sqrt(4 * np.pi), 0, 1)
    logits = columns("opacity")[:, 0]
    opacities = np.exp(-np.logaddexp(0, -logits))

    # Standard 3DGS stores wxyz. Batch the shared xyzw rotation formula.
    q = columns("rot_1", "rot_2", "rot_3", "rot_0")
    norm = np.hypot.reduce(q, axis=1, keepdims=True)
    if np.any(norm == 0) or not np.isfinite(norm).all():
        raise ValueError(f"{path}: invalid quaternion")
    R = rotation((q / norm).T).transpose(2, 0, 1)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        variance = np.exp(2 * columns("scale_0", "scale_1", "scale_2"))
        cov = (R * variance[:, None, :]) @ R.transpose(0, 2, 1)
    if not np.isfinite(cov).all() or np.linalg.eigvalsh(cov).min() <= 0:
        raise ValueError(f"{path}: invalid Gaussian scales")
    return Cloud(means, cov, colors, opacities)
