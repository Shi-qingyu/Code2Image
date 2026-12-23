"""CPU replay of the two genesis_ball_v2 shots using the simulated rigid spheres."""

import filecmp
from pathlib import Path

import numpy as np
from PIL import Image

from ..video import video_writer


# The light and material are shared by both sides, including the deletion case.
_LIGHT = np.array([-0.91, -0.24, 1.0])
_LIGHT /= np.linalg.norm(_LIGHT)
_RGB = {"ball": (226, 32, 21), "blue": (21, 80, 211)}
_GRAIN = np.random.default_rng(0).normal(size=(128, 128, 128)).astype(np.float32)


def camera(scene, group):
    """Reframe at the camera, leaving the Genesis poses and contact plane intact."""
    view = np.array(scene["view"], float)
    eye = np.array(scene["camera_position"], float)
    # With the registered 30 degree lens, allow space for the full drop and
    # for both ends of the unobstructed roll. All variants share the same view.
    if group == "drop":
        eye += [-0.015, -0.11, -0.007]
    else:
        eye += [0, -0.01, -0.10]
    view[:3, 3] = -view[:3, :3] @ eye
    return dict(scene, view=view.tolist(), camera_position=eye.tolist())


def backdrop(photo, group, width, height):
    """Sample the unoccupied left side of the original high-resolution set."""
    with Image.open(photo) as image:
        w, h = image.size
        # In genesis_ball_v2 the ball starts at x=30% and the two baked
        # shadows at x=35%. The rolling shot looks lower across the table.
        box = (0, 0, int(w * .29), h) if group == "drop" else (
            0, int(h * .44), int(w * .33), h)
        plate = image.convert("RGB").resize((width, height), Image.Resampling.LANCZOS, box)
    y, x = np.ogrid[:height, :width]
    falloff = 1 - .14 * (x / width)**2 - .10 * (y / height - .4)**2
    return (np.array(plate) * falloff[..., None]).astype(np.uint8)


def _shadow(frame, ground, center, radius):
    # Distance between each table-to-light ray and the sphere center. Widen
    # the penumbra with height. The contact shadow remains directly underneath.
    roi, x, y = ground
    dx, dy, z = (center[0] - x) / radius, (center[1] - y) / radius, center[2] / radius
    along = dx * _LIGHT[0] + dy * _LIGHT[1] + z * _LIGHT[2]
    d2 = dx * dx + dy * dy + z * z
    distance = np.sqrt(np.maximum(0, d2 - np.maximum(along, 0)**2))
    penumbra = .08 + .14 * z
    shadow = np.clip(.5 + (1 - distance) / (2 * penumbra), 0, 1)
    shade = 1 - .47 * shadow**2 * (3 - 2 * shadow) / (1 + .045 * (z - 1)**2)
    shade *= 1 - .79 * np.exp(-2.3 * (d2 - 1).clip(0))
    frame[roi] = np.rint(frame[roi] * shade[..., None])


def _surface(normal, ray, rotation, color, height):
    # A faint mould line and rubber grain rotate with the rigid body. Highlights
    # and bounce light stay in world coordinates, even on a spinning sphere.
    local = normal @ rotation
    grain = _GRAIN[tuple(np.clip(63.5 + 62 * local, 0, 127).astype(int).T)]
    seam = np.exp(-((local @ [.35, .88, .32]) / .018)**2)
    incident = normal @ _LIGHT
    diffuse = .5 * (incident + np.sqrt(incident * incident + .08))
    up = normal[..., 2]
    light = .34 + .14 * up + .62 * diffuse**.72
    light *= 1 + .019 * grain - .15 * seam
    half = _LIGHT - ray
    spec = np.maximum(0, (normal * half).sum(-1) / np.linalg.norm(half, axis=-1))
    gloss = (39 * spec**9 + 138 * spec**60) * (1 + .18 * grain)
    rim = np.maximum(0, normal @ [.83, .38, .4])**4
    reflected = np.maximum(0, -up)**2
    rgb = (light[..., None] * color + gloss[..., None] * [1, .95, .85]
           + rim[..., None] * [74, 65, 54] + reflected[..., None] * [54, 23, 12])
    return rgb * (1 - .7 * np.exp(-6 * np.maximum(0, height + up)))[..., None]


class Tabletop:
    def __init__(self, scene, background):
        self.background = background
        self.colors = _RGB
        self.eye = np.array(scene["camera_position"])
        self.view, self.K = np.array(scene["view"]), np.array(scene["K"])
        self.radius = {o["id"]: o["size"][0] / 2 for o in scene["objects"] if o["id"] in _RGB}
        self.floor = next(o["position"][2] for o in scene["objects"] if o["id"] == "table")
        # Inverse-project just the strip of tabletop containing the shadow paths.
        self.focal = self.K[0, 0]
        _, v = self.project([0, 0, self.floor])
        h, w = background.shape[:2]
        top = max(0, int(v - .14 * h))
        y, x = np.mgrid[top:h, :w]
        rays = self._rays(x, y)
        scale = (self.floor - self.eye[2]) / rays[..., 2]
        self.ground = (slice(top, h), self.eye[0] + scale * rays[..., 0],
                       self.eye[1] + scale * rays[..., 1])

    def project(self, point):
        p = self.K @ self.view[:3] @ np.r_[point, 1.]
        return p[:2] / p[2]

    def _rays(self, x, y):
        pixels = np.stack((x, y, np.ones_like(x)), axis=-1)
        return (pixels @ np.linalg.inv(self.K).T @ self.view[:3, :3]).astype(np.float32)

    def _shade(self, name, center, rotation, normal, ray):
        height = (center[2] - self.floor) / self.radius[name]
        return _surface(normal, ray, rotation, self.colors[name], height)

    def _sphere(self, frame, depth, name, center, rotation):
        # Solve the quadratic for the nearest ray/sphere intersection. Use
        # subpixel coverage along the silhouette and a depth buffer at contact.
        r = self.radius[name]
        c = center - self.eye
        u, v = self.project(center)
        z = self.view[2, :3] @ c
        if z <= r:
            raise ValueError(f"{name} intersects or is behind camera at {center}")
        pad = int(1.2 * self.focal * r / z) + 2
        h, w = frame.shape[:2]
        y, x = np.mgrid[int(v)-pad:int(v)+pad, int(u)-pad:int(u)+pad]
        ray = self._rays(x, y)
        ray /= np.linalg.norm(ray, axis=-1, keepdims=True)
        t = ray @ c
        dist = np.linalg.norm(t[..., None] * ray - c, axis=-1)
        alpha = np.clip(.5 + (r - dist) * self.focal / z, 0, 1)
        hit = alpha > 0
        if (not hit.any() or x[hit].min() < 1 or y[hit].min() < 1
                or x[hit].max() >= w - 1 or y[hit].max() >= h - 1):
            raise ValueError(f"{name} outside the tabletop shot at {center}")
        t = t[hit] - np.sqrt(np.maximum(0, r*r - dist[hit]**2))
        x, y, ray, a = x[hit], y[hit], ray[hit], alpha[hit, None]
        normal = (ray * t[:, None] - c) / r
        rgb = self._shade(name, center, rotation, normal, ray)
        visible = t < depth[y, x]
        frame[y, x] = np.where(visible[:, None], rgb.clip(0, 255) * a + frame[y, x] * (1 - a),
                               frame[y, x])
        depth[y, x] = np.minimum(depth[y, x], t)

    def draw(self, motion):
        frame = self.background.copy()
        depth = np.full(frame.shape[:2], np.inf, np.float32)
        centers = {name: motion[name + "__pos"].astype(float) for name in self.radius}
        for name, center in centers.items():
            _shadow(frame, self.ground, center - [0, 0, self.floor], self.radius[name])
        for name, center in centers.items():
            self._sphere(frame, depth, name, center, motion[name + "__rot"])
        return frame


def render(scene, motion: Path, target: Path):
    with Image.open(scene["background"]) as bg:
        shot = Tabletop(scene, np.array(bg))
    tmp = target.with_suffix(".part.mp4")
    with video_writer(tmp, scene["width"], scene["height"], scene["fps"]) as write:
        for i in range(scene["frames"]):
            with np.load(motion / f"{i:05d}.npz", allow_pickle=False) as poses:
                write(shot.draw(poses))
    # Leave the reference timestamp alone on deterministic replays so a
    # resumed batch can reuse expensive, matching Ref2VA jobs.
    if target.is_file() and filecmp.cmp(tmp, target, shallow=False):
        tmp.unlink()
    else:
        tmp.replace(target)
