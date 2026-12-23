"""Render motion proxies directly from edited PhyCoVE rigid transforms, without RGB."""

import json
from pathlib import Path

import numpy as np

from ..video import video_writer
from .draft_geometry import _box, _CORNERS, _sphere
from .phycove import FPS, SECONDS


WIDTH, HEIGHT = 640, 360
COLORS = np.array([[216, 84, 48], [42, 122, 165], [34, 151, 115],
                   [163, 92, 178], [230, 158, 43], [88, 90, 160]])
LIGHT = np.array([-.35, -.6, -.72])


class Camera:
    """Blender horizontal sensor fit, square pixels, integer pixel centers."""

    def __init__(self, camera):
        if (camera["resolution"] != [1280, 720] or camera["sensor_fit"] not in ("AUTO", "HORIZONTAL")
                or camera["projection"] not in ("perspective", "orthographic")):
            raise ValueError("Unsupported PhyCoVE camera")
        self.ortho = camera["projection"] == "orthographic"
        self.scale = (WIDTH / camera["ortho_scale"] if self.ortho else
                      WIDTH * camera["lens_mm"] / camera["sensor_width_mm"])
        self.principal = np.array([(WIDTH - 1) / 2 - WIDTH * camera["shift_x"],
                                   (HEIGHT - 1) / 2 + WIDTH * camera["shift_y"]])
        y, x = np.indices((HEIGHT, WIDTH))
        self.xy = (np.stack((x, y), axis=-1) - self.principal) / self.scale

    def project(self, points):
        uv = points[..., :2]
        if not self.ortho:
            uv = uv / points[..., 2:]
        return self.principal + self.scale * uv

    def rays(self, bounds):
        """Only test pixels in the projection of the object's bounding box."""
        if bounds[:, 2].max() <= 0:
            return None
        if bounds[:, 2].min() > 0 or self.ortho:
            uv = self.project(bounds)
            x0, y0 = np.clip(np.floor(uv.min(0)), 0, [WIDTH, HEIGHT]).astype(int)
            x1, y1 = np.clip(np.ceil(uv.max(0)) + 1, 0, [WIDTH, HEIGHT]).astype(int)
            if x0 >= x1 or y0 >= y1:
                return None
            roi = np.s_[y0:y1, x0:x1]
        else:
            roi = np.s_[:, :]
        xy = self.xy[roi]
        rays = np.ones((*xy.shape[:2], 3))
        if self.ortho:
            rays[..., :2] = 0
            origin = np.zeros_like(rays)
            origin[..., :2] = xy
        else:
            rays[..., :2] = xy
            origin = 0.
        return roi, origin, rays


def geometry(name, obj):
    if "radius" in obj:
        return "sphere", np.full(3, obj["radius"], dtype=float)
    if "dimensions" in obj:
        half = np.asarray(obj["dimensions"], dtype=float) / 2
        if "ball" in name.lower() and half.min() > .98 * half.max():
            return "sphere", np.full(3, half.mean())
        return "box", half
    if obj.get("static"):
        return "omitted", None
    raise ValueError(f"No proxy dimensions for {name}")


def draw(camera, objects, frame):
    """Camera-space z-buffer. A surface stripe on each sphere makes spin visible."""
    view = np.diag([1., -1., -1., 1.]) @ np.linalg.inv(frame["camera_matrix_world"])
    rgb = np.full((HEIGHT, WIDTH, 3), 229, np.uint8)
    depth = np.full((HEIGHT, WIDTH), np.inf)
    for i, (name, (shape, half)) in enumerate(objects.items()):
        state = frame[name]
        if not state["present"] or shape == "omitted":
            continue
        pose = view @ np.asarray(state["matrix_world"])
        center, rotation = pose[:3, 3], pose[:3, :3]
        corners = _CORNERS * half
        if shape == "box":
            corners = corners @ rotation.T
        region = camera.rays(center + corners)
        if region is None:
            continue
        roi, origin, rays = region
        offset = center - origin
        if shape == "box":
            z = _box(rays, offset, rotation, half)
        elif camera.ortho:
            delta = half[0] ** 2 - np.square(offset[..., :2]).sum(axis=-1)
            z = np.where(delta >= 0, center[2] - np.sqrt(delta.clip(min=0)), np.inf)
        else:
            z = _sphere(rays, center, half[0])
        mask = (z > 0) & (z < depth[roi])
        if not mask.any():
            continue
        depth[roi][mask] = z[mask]
        local = ((rays * np.where(mask, z, 0)[..., None] - offset)[mask] @ rotation) / half
        if shape == "box":
            normal = np.eye(3)[np.abs(local).argmax(axis=-1)] * np.sign(local)
        else:
            normal = local
        shade = .58 + .48 * ((normal @ rotation.T) @ LIGHT).clip(0, 1)
        color = shade[:, None] * COLORS[i % len(COLORS)]
        if shape == "sphere":
            stripe = (np.abs(local[:, 0]) < .105) | ((np.abs(local[:, 1]) < .085) & (local[:, 0] > 0))
            color[stripe] *= .48
        rgb[roi][mask] = color.clip(0, 255).astype(np.uint8)
    return rgb


def render(transforms: Path, output: Path, scene: str, case_id: str) -> dict:
    data = json.loads(transforms.read_text("utf-8"))
    frames = data["frames"]
    if (data["scene"] != scene or data["case_id"] != case_id or data["fps"] != FPS
            or len(frames) != FPS * SECONDS or any(
                f["frame_index"] != i + 1 or abs(f["time_sec"] - i / FPS) > 1e-4
                for i, f in enumerate(frames))):
        raise ValueError(f"Wrong case or time base in {transforms}")
    camera = Camera(data["camera"])
    objects = {key: geometry(key, obj) for key, obj in data["objects"].items()}
    # The rigid pendulum benchmark also records two thin ropes with box poses.
    if not any(obj["kind"] == "rigid" for obj in data["objects"].values()):
        raise ValueError(f"Expected rigid bodies in {transforms}")
    part = output.with_suffix(".part.mp4")
    with video_writer(part, WIDTH, HEIGHT, FPS) as write:
        for frame in frames:
            write(draw(camera, objects, frame))
    part.replace(output)
    return {key: shape for key, (shape, _) in objects.items()}
