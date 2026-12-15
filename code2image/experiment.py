"""Paired spin observability experiment. Measure uncompressed RGB before encoding."""

from dataclasses import replace

import numpy as np

from .physics import simulate


def spin_control(scene, trajectory, name):
    """Simulate again without spin. Reject cases where this changes the path."""
    ids = [o.id for o in scene.objects]
    if name not in ids:
        raise ValueError(f"unknown object {name!r}")
    i = ids.index(name)
    obj = scene.objects[i]
    if (len(obj.gaussians) != 1 or obj.gaussians[0].shape != "sphere"
            or any(obj.gaussians[0].position) or not any(obj.angular_velocity)):
        raise ValueError("spin test requires one sphere at the body center with nonzero spin")
    objects = list(scene.objects)
    objects[i] = replace(obj, angular_velocity=(0, 0, 0))
    control = simulate(replace(scene, objects=tuple(objects)))
    delta = np.linalg.norm(trajectory.positions - control.positions, axis=2).max()
    if delta > 1e-8 or np.max(np.abs(control.angular_velocities[:, i])) > 1e-8:
        raise ValueError("spin also changes translation or control spins up. Try friction=0 on a level track")
    return i, control, float(delta)


def disk_mask(scene, view, K, center, radius):
    """Use the central 80% of the projected sphere to avoid measuring edges."""
    x, y, z = view[:3, :3] @ center + view[:3, 3]
    if z <= radius:
        raise ValueError("spin test requires the ball to remain in front of the camera")
    u, v, _ = K @ [x / z, y / z, 1]
    r = K[0, 0] * radius / z
    yy, xx = np.ogrid[:scene.height, :scene.width]
    disk = (xx - u)**2 + (yy - v)**2 <= (0.8 * r)**2
    if not disk.any():
        raise ValueError("spin test ball outside the frame or too small")
    return disk


def rgb_difference(pair, mask):
    a, b = pair
    return float(np.abs(a[mask].astype(float) - b[mask]).mean() / 255)
