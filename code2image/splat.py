"""CPU rasterizer for RGB 3D Gaussians, using an OpenCV pinhole camera."""

import numpy as np


def _project(means, covariances, view, K):
    """Project visible centers and push covariance through the perspective Jacobian."""
    camera = means @ view[:3, :3].T + view[:3, 3]
    ids = np.flatnonzero(camera[:, 2] > 1e-4)
    ids = ids[np.argsort(-camera[ids, 2], kind="stable")]
    homogeneous = camera[ids] @ K.T
    z = homogeneous[:, 2:]
    uv = homogeneous[:, :2] / z
    jac = (K[:2] - uv[:, :, None] * K[2]) / z[:, :, None]
    jac = jac @ view[:3, :3]
    covariance = jac @ covariances[ids] @ jac.transpose(0, 2, 1)
    return ids, uv, covariance


def render_splats(means, covariances, colors, opacities, view, K, background):
    """Splat world Gaussians onto a uint8 RGB background, returning a new RGB image.

    Inputs are (N,3) centers, (N,3,3) positive definite covariances, (N,3)
    colors and (N,) peak opacities in [0,1]. The 4x4 view maps world to
    camera (+z forward, +y down), K uses integer pixel centers. As in 3DGS,
    perspective is linearized per splat and ordering uses center depth.
    """
    ids, uv, cov = _project(
        np.asarray(means, dtype=float), np.asarray(covariances, dtype=float),
        np.asarray(view), np.asarray(K),
    )
    # Approximate a one-pixel box filter by a Gaussian of equal variance.
    # Preserve the projected integral when broadening subpixel Gaussians.
    xx, xy, yy = cov[:, 0, 0], cov[:, 0, 1], cov[:, 1, 1]
    area2 = xx * yy - xy**2
    xx, yy = xx + 1 / 12, yy + 1 / 12
    det = xx * yy - xy**2
    peaks = np.asarray(opacities)[ids] * np.sqrt(np.maximum(area2, 0) / det)
    # Complete the square instead of subtracting large quadratic terms for
    # thin, rotated splats. Distance^2 = a dx^2 + c (dy - b dx)^2.
    coefficients = np.column_stack((1 / xx, xy / xx, xx / det))

    height, width = background.shape[:2]
    # At 3.5 sigma opacity is below 1/255. The marginal variances give the
    # bounding rectangle even for a tilted, highly eccentric ellipse.
    extent = 3.5 * np.sqrt(np.column_stack((xx, yy)))
    lo = np.ceil(uv - extent).clip(0, (width, height)).astype(int)
    hi = (np.floor(uv + extent) + 1).clip(0, (width, height)).astype(int)
    active = np.flatnonzero(np.all(hi > lo, axis=1) & (peaks > 0))

    # Contiguous color planes avoid strided per-pixel broadcasts in each patch.
    frame = np.ascontiguousarray(background.transpose(2, 0, 1), dtype=np.float32)
    palette = np.asarray(colors, dtype=np.float32)[ids, :, None, None] * 255
    coords = np.arange(max(width, height), dtype=np.float32)
    uv, coefficients, peaks = (v.astype(np.float32) for v in (uv, coefficients, peaks))
    for i in active:
        x0, y0 = lo[i]
        x1, y1 = hi[i]
        dx = coords[x0:x1] - uv[i, 0]
        dy = coords[y0:y1, None] - uv[i, 1]
        a, b, c = coefficients[i]
        distance2 = a * dx**2 + c * (dy - b * dx)**2
        alpha = peaks[i] * np.exp(-0.5 * distance2)
        patch = frame[:, y0:y1, x0:x1]
        patch += alpha * (palette[i] - patch)

    rgb = np.rint(frame).clip(0, 255).transpose(1, 2, 0)
    return np.ascontiguousarray(rgb, dtype=np.uint8)
