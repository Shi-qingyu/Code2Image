"""Screen-space tracking check for the marked basketball in examples/roll.json."""

from contextlib import closing
import json

import imageio_ffmpeg
import numpy as np

from .geometry import MARKER, rotation
from .scene import parse_scene


def _marker(rgb, center, r):
    """Centroid of warm ivory pixels inside the ball. Do not use predicted angle."""
    v, u = np.ogrid[:rgb.shape[0], :rgb.shape[1]]
    y, x = np.where((u-center[0])**2 + (v-center[1])**2 < (0.92*r)**2)
    red, green, blue = rgb[y, x].astype(float).T
    paint = ((red > 128) & (green > 0.76*red) & (blue > 0.64*red)
             & (red > 1.12*blue) & (green > 1.12*blue))
    if paint.sum() < max(4, 0.005*np.pi*r*r):
        return None
    return np.array([x[paint].mean(), y[paint].mean()])


def score_video(folder, video, object_id="basketball"):
    """Compare projected and observed marker bearings about the reference center."""
    scene = parse_scene(json.loads((folder / "scene.json").read_text("utf-8")))
    with np.load(folder / "trajectory.npz") as tr:
        idx = tr["ids"].tolist().index(object_id)
        positions, quats = tr["positions"][:, idx], tr["rotations"][:, idx]
        view, K = tr["view"], tr["K"]
    parts = scene.objects[idx].gaussians
    if len(parts) != 1 or parts[0].texture != "basketball":
        raise ValueError("score requires a single marked basketball")
    g = parts[0]
    radius = g.scale[0]
    errors = []
    visible = 0
    with closing(imageio_ffmpeg.read_frames(str(video))) as frames:
        info = next(frames)
        if info["size"] != (scene.width, scene.height) or info["fps"] != scene.fps:
            raise ValueError("video size and fps must match the reference trajectory")
        for p, q, frame in zip(positions, quats, frames, strict=True):
            R = rotation(q)
            xyz = view[:3, :3] @ (p + R @ g.position) + view[:3, 3]
            normal = view[:3, :3] @ R @ rotation(g.rotation) @ MARKER
            if xyz[2] <= radius or -normal @ xyz < 0.35 * np.linalg.norm(xyz):
                continue  # The mark is on the far side or near the silhouette.
            point = xyz + normal * radius
            center = (K @ xyz)[:2] / xyz[2]
            target = (K @ point)[:2] / point[2] - center
            r = K[0, 0] * radius / xyz[2]
            if np.linalg.norm(target) < 0.15*r:
                continue  # A bearing near the center is ill-conditioned.
            visible += 1
            rgb = np.frombuffer(frame, dtype=np.uint8).reshape(scene.height, scene.width, 3)
            measured = _marker(rgb, center, r)
            if measured is None:
                continue
            direction = measured - center
            if np.linalg.norm(direction) < 0.05*r:
                continue
            angle = np.angle(complex(*direction) / complex(*target), deg=True)
            errors.append(abs(float(angle)))
    return {"visible_frames": visible, "detected_frames": len(errors),
            "mean_abs_bearing_error_deg": float(np.mean(errors)) if errors else None}
