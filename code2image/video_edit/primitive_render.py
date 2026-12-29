"""CPU rendering of rigid and deformable Genesis trajectories."""

from contextlib import closing
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import imageio_ffmpeg
import numpy as np
from PIL import Image

from .particle_render import ParticleBody


_CORNERS = np.array(list(product((-1, 1), repeat=3)))
_NEAR = 1e-5


def _slab(direction, center, half):
    """Depth interval inside one pair of parallel faces, including axial rays."""
    parallel = np.abs(direction) < 1e-12
    inv = 1. / np.where(parallel, 1., direction)
    a, b = (center - half) * inv, (center + half) * inv
    limit = np.where(np.abs(center) <= half, np.inf, -np.inf)
    return np.where(parallel, -limit, np.minimum(a, b)), np.where(parallel, limit, np.maximum(a, b))


def _round_entry(ray, center, radii, lo=-np.inf, hi=np.inf):
    """Intersect an ellipsoid (3 axes) or a finite cylinder (2 axes + Z slab)."""
    d, c = ray / radii, center / radii
    a = np.einsum("...i,...i->...", d, d)
    b = d @ c
    distance = c @ c - 1.
    disc = b * b - a * distance
    root = np.sqrt(np.maximum(disc, 0.))
    # An axial ray within a cylinder may only intersect its flat ends.
    parallel = a < 1e-24
    denominator = np.where(parallel, 1., a)
    limit = np.inf if distance <= 0 else -np.inf
    start = np.maximum(lo, np.where(parallel, -limit, (b - root) / denominator))
    end = np.minimum(hi, np.where(parallel, limit, (b + root) / denominator))
    return np.where((disc >= 0) & (start <= end), start, np.inf)


def _entry(shape, ray, center, half):
    if shape == "box":
        lo, hi = _slab(ray, center, half)
        start, end = lo.max(axis=-1), hi.min(axis=-1)
        return np.where(start <= end, start, np.inf)
    if shape in ("sphere", "ellipsoid"):
        return _round_entry(ray, center, half)
    if shape not in ("cylinder", "capsule"):
        raise ValueError(f"Unsupported primitive {shape!r}")
    # Capsule size includes both rounded ends. The solid is the union of
    # a short cylinder and two spheres, in the part's local coordinates.
    length = half[2] if shape == "cylinder" else half[2] - half[0]
    lo, hi = _slab(ray[..., 2], center[2], length)
    depth = _round_entry(ray[..., :2], center[:2], half[:2], lo, hi)
    if shape == "capsule":
        for dz in (-length, length):
            cap = _round_entry(ray, center + [0., 0., dz], half[0])
            depth = np.minimum(depth, cap)
    return depth


def _normal(shape, points, half):
    if shape == "box":
        axes = np.abs(points / half).argmax(axis=1)
        return np.eye(3)[axes] * np.sign(points)
    if shape == "capsule":
        length = half[2] - half[0]
        points[:, 2] -= np.clip(points[:, 2], -length, length)
    else:
        points /= half**2
        if shape == "cylinder":
            caps = np.abs(points[:, 2] * half[2]) >= 1. - 1e-7
            points[caps, :2] = 0.
            points[~caps, 2] = 0.
    return points / np.linalg.norm(points, axis=1, keepdims=True)


def _shade(color, normal, ray):
    # A broad key above the camera and a softer fill keep dark parts legible.
    light = np.array([-.48, -.64, -.6])
    diffuse = .60 - .08 * normal[:, 1] + .41 * np.maximum(normal @ light, 0.)
    halfway = light - ray / np.linalg.norm(ray, axis=1, keepdims=True)
    halfway /= np.linalg.norm(halfway, axis=1, keepdims=True)
    gloss = .16 * np.maximum(np.einsum("ij,ij->i", normal, halfway), 0.)**28
    rgb = diffuse[:, None] * color + gloss[:, None]
    return np.rint(255 * rgb.clip(0., 1.)).astype(np.uint8)


class _Renderer:
    def __init__(self, scene, program, *, particle_size=None):
        self.objects = {}
        self.particles = {}
        self.cavities = {o["id"]: o["cavity"] for o in scene["objects"] if o.get("cavity")}
        if particle_size is None:
            particle_size = scene.get("particle_size", .01)
        for obj in scene["objects"]:
            if obj["shape"] == "plane":
                continue
            name = obj["id"]
            solver = program["bodies"][name]["solver"]
            if solver == "mpm":
                material = program["bodies"][name]["material"]
                self.particles[name] = ParticleBody(obj, material, particle_size)
                continue
            if solver not in ("rigid", "static"):
                raise ValueError(f"{name}: unsupported solver {solver}")
            self.objects[name] = (solver, obj["parts"])
        w, h = scene["width"], scene["height"]
        with Image.open(scene["background"]) as plate:
            background = plate.convert("RGB").resize((w, h), Image.Resampling.LANCZOS)
        self.factor = s = 2 if w * h <= 512**2 else 1
        self.background = np.array(background.resize((w*s, h*s), Image.Resampling.NEAREST))
        self.view = np.asarray(scene["view"])
        self.K = np.array(scene["K"], dtype=float)
        self.K[:2] *= s
        self.K[:2, 2] += (s - 1) / 2
        y, x = np.indices((h*s, w*s))
        self.rays = np.stack((x, y, np.ones_like(x)), axis=-1) @ np.linalg.inv(self.K).T
        self.fixed_key = None

    def _draw_part(self, image, depth, part, position, rotation):
        center = position + rotation @ part["offset"]
        R = rotation @ part["rotation"]
        half = np.asarray(part["size"]) / 2
        # Project the oriented bounding box. Near-plane crossings require
        # testing the entire viewport to avoid dropping visible fragments.
        corners = (_CORNERS * half) @ R.T + center
        if corners[:, 2].max() <= _NEAR:
            return
        h, w = depth.shape
        x0, y0, x1, y1 = 0, 0, w, h
        if corners[:, 2].min() > _NEAR:
            uv = corners @ self.K.T
            xy = uv[:, :2] / uv[:, 2:]
            x0, y0 = np.clip(np.floor(xy.min(axis=0)), 0, [w, h]).astype(int)
            x1, y1 = np.clip(np.ceil(xy.max(axis=0)) + 1, 0, [w, h]).astype(int)
            if x0 >= x1 or y0 >= y1:
                return
        roi = np.s_[y0:y1, x0:x1]
        # Rays have camera Z = 1. Transforming both ray and center into
        # local axes lets every part share one camera-space depth buffer.
        rays = self.rays[roi]
        local, c = rays @ R, center @ R
        z = _entry(part["shape"], local, c, half)
        hit = (z > _NEAR) & (z < depth[roi])
        if not hit.any():
            return
        depth[roi][hit] = z[hit]
        points = local[hit] * z[hit, None] - c
        normal = _normal(part["shape"], points, half) @ R.T
        image[roi][hit] = _shade(part["color"], normal, rays[hit])

    def draw(self, state):
        fixed, moving, vessels = [], [], {}
        for name, (solver, _) in self.objects.items():
            if not bool(state.get(name + "__present", True)):
                continue
            pos, rot = state[name + "__pos"], state[name + "__rot"]
            if name in self.cavities:
                vessels[name] = (self.cavities[name], self.view[:3, :3] @ pos + self.view[:3, 3],
                                 self.view[:3, :3] @ rot)
            (fixed if solver == "static" else moving).append((name, pos, rot))

        def draw_all(bodies, image, depth):
            for name, pos, rot in bodies:
                position = self.view[:3, :3] @ pos + self.view[:3, 3]
                rotation = self.view[:3, :3] @ rot
                for part in self.objects[name][1]:
                    self._draw_part(image, depth, part, position, rotation)

        # Cache fixed geometry and its depths, including timed removals.
        key = [(name, pos.tobytes(), rot.tobytes()) for name, pos, rot in fixed]
        if key != self.fixed_key:
            self.plate = self.background.copy()
            self.depth = np.full(self.plate.shape[:2], np.inf)
            draw_all(fixed, self.plate, self.depth)
            self.fixed_key = key
        image, depth = self.plate.copy(), self.depth.copy()
        draw_all(moving, image, depth)
        for name, body in self.particles.items():
            if bool(state.get(name + "__present", True)):
                body.draw(image, depth, self.K, self.view, self.rays,
                          state[name + "__particles"], state[name + "__F"], vessels.get(body.container))
        if self.factor > 1:
            return np.asarray(Image.fromarray(image).reduce(self.factor))
        return image


def render(scene, program, folder: Path, motion: Path, *, particle_size=None) -> Path:
    """Stream the saved poses in frame order, publishing only a complete clip."""
    renderer = _Renderer(scene, program, particle_size=particle_size)
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / "reference.mp4"
    w, h = scene["width"], scene["height"]
    with TemporaryDirectory(dir=folder) as tmp:
        staged = Path(tmp) / target.name
        writer = imageio_ffmpeg.write_frames(
            staged, (w, h), fps=scene["fps"], macro_block_size=1, codec="libx264", quality=8,
            pix_fmt_out="yuv444p" if w % 2 or h % 2 else "yuv420p",
            output_params=["-threads", "2", "-movflags", "+faststart"])
        with closing(writer):
            next(writer)
            for i in range(scene["frames"]):
                with np.load(motion / f"{i:05d}.npz", allow_pickle=False) as frame:
                    writer.send(renderer.draw(frame).tobytes())
        staged.replace(target)
    return target
