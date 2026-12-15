"""Camera and object-space texture shared by the two rendering backends."""

import numpy as np

MARKER = np.array([0.34, -0.86, 0.38])
MARKER /= np.linalg.norm(MARKER)


def rotation(q):
    """3x3 active rotation for a normalized xyzw quaternion."""
    x, y, z, w = q
    return np.array([
        [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)],
    ])


def camera_matrices(scene):
    """Return world-to-camera (+Z forward, Y down) and pinhole intrinsics."""
    c = scene.camera
    forward = np.subtract(c.target, c.eye)
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, c.up)
    right /= np.linalg.norm(right)
    view = np.eye(4)
    view[:3, :3] = np.stack([right, np.cross(forward, right), forward])
    view[:3, 3] = -view[:3, :3] @ c.eye
    f = 0.5 * scene.height / np.tan(np.deg2rad(c.fov_y / 2))
    K = np.array([[f, 0, (scene.width-1)/2], [0, f, (scene.height-1)/2], [0, 0, 1]])
    return view, K


def texture(points, color, kind):
    """Continuous pattern evaluated in the local frame, shared by mesh and splats."""
    colors = np.broadcast_to(np.asarray(color, dtype=float), points.shape).copy()
    if kind == "basketball":
        x, y, z = points.T
        # Two great circles, two bowed seams and an asymmetric ivory paint mark.
        seams = np.minimum.reduce([np.abs(x), np.abs(z), np.abs(np.abs(x) - 0.66 + 0.36*z*z)])
        ink = np.clip((0.08 - seams) / 0.055, 0, 1)
        colors += ink[:, None] * ((0.075, 0.060, 0.072) - colors)
        colors[(points @ MARKER) > 0.975] = (1.0, 0.94, 0.74)
    return colors


def spheres(scene, positions, rotations):
    return [(p + rotation(q) @ g.position, g.scale[0], g.opacity)
            for obj, p, q in zip(scene.objects, positions, rotations)
            for g in obj.gaussians if g.shape == "sphere"]


def shade(colors, normals, points, occluders):
    """Diffuse light from upper left, cool fill and a warm rim light."""
    key = np.maximum(normals @ (-0.40, -0.48, 0.78), 0)
    rim = np.maximum(normals @ (0.76, 0.57, 0.31), 0)**3
    light = 0.53 + 0.53 * key
    # A sphere blocks a fraction of the diffuse sky seen by the receiver.
    for center, radius, opacity in occluders:
        d = center - points
        distance = np.maximum(np.linalg.norm(d, axis=1), radius)
        cos = np.maximum(np.sum(d * normals, axis=1) / distance, 0)
        light *= 1 - 0.78 * opacity * cos * (radius / distance)**2
    return np.clip(colors * light[:, None] + rim[:, None] * (0.31, 0.24, 0.16), 0, 1)


def backdrop(scene):
    """Static studio backdrop, independent of scene state and representation."""
    y, x = np.mgrid[0:scene.height, 0:scene.width]
    r2 = ((x / scene.width - 0.46) * 1.45)**2 + (y / scene.height - 0.56)**2
    light = np.exp(-3.5 * r2)
    return np.rint((12, 20, 34) + light[:, :, None] * (36, 48, 56)).astype(np.uint8)
