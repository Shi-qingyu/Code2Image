"""CPU projections of a saved tabletop world. No simulation takes place here."""

import json
import os
from pathlib import Path
import sys

import imageio_ffmpeg
import numpy as np
from PIL import Image

from ..runtime import run_worker
from ..video import video_writer
from . import ball_render
from .draft_geometry import Geometry


MODES = ("opencv", "flat", "gray", "depth", "textured")


def _plate(shot, color):
    """Fixed studio wall and wood grain when no photographed plate is supplied."""
    h, w = shot.background.shape[:2]
    y, x = np.ogrid[:h, :w]
    top = shot.project([0, 0, shot.floor])[1] - .23 * h
    grain = .98 + .03 * np.cos(.38*y + .01*x) + .04 * np.sin(2.4*y + np.sin(.03*x))
    rgb = np.where((y >= top)[..., None], color * grain[..., None], [201, 196, 186])
    falloff = 1 - .12 * (x / w)**2 - .08 * (y / h - .4)**2
    return (rgb * falloff[..., None]).clip(0, 255).astype(np.uint8)


class _Shot(ball_render.Tabletop):
    """Use the v2 camera, shadows and material while varying the sphere shading."""

    def __init__(self, world, mode, folder):
        self.mode = mode
        self.bodies = {o["id"]: o for o in world["objects"] if o["shape"] == "sphere"}
        floor = next(o for o in world["objects"] if o["id"] == "table")
        if not self.bodies or not self.bodies.keys() <= {"ball", "blue"}:
            raise ValueError("expected tabletop spheres named ball or blue")
        objects = [dict(floor, position=floor["positions"][0]), *self.bodies.values()]
        w, h = world["width"], world["height"]
        super().__init__(dict(world, objects=objects), np.zeros((h, w, 3), np.uint8))
        self.colors = {k: o["color"] for k, o in self.bodies.items()}
        if mode == "opencv":
            self.background[:] = [225, 225, 225]
        elif mode == "depth":
            # One linear mapping for the entire shot. Black is reserved for background.
            zs = np.concatenate([(np.array(o["positions"]) - self.eye) @ self.view[2, :3]
                                 for o in self.bodies.values()])
            r = max(self.radius.values())
            self.near, self.far = zs.min() - r, zs.max() + r
        elif world.get("background"):
            with Image.open(folder / world["background"]) as image:
                self.background = np.array(image.convert("RGB").resize((w, h), Image.Resampling.LANCZOS))
        else:
            self.background = _plate(self, floor["color"])

    def frame(self, index):
        centers = {k: np.array(o["positions"][index]) for k, o in self.bodies.items()}
        if self.mode == "opencv":
            import cv2

            frame = self.background.copy()
            # A 2D painter's algorithm, with coordinates in 1/256 pixel units.
            z = {k: self.view[2, :3] @ (c - self.eye) for k, c in centers.items()}
            for name in sorted(z, key=z.get, reverse=True):
                if z[name] <= self.radius[name]:
                    raise ValueError(f"{name} intersects or is behind camera")
                xy = tuple(np.rint(256 * self.project(centers[name])).astype(int))
                radius = round(256 * self.focal * self.radius[name] / z[name])
                cv2.circle(frame, xy, radius, self.colors[name], -1, cv2.LINE_AA, 8)
            return frame
        motion = {}
        for k, center in centers.items():
            motion[k + "__pos"] = center
            motion[k + "__rot"] = np.array(self.bodies[k]["rotations"][index])
        return self.draw(motion)

    def _shade(self, name, center, rotation, normal, ray):
        if self.mode == "flat":
            return np.array(self.colors[name])
        if self.mode == "gray":
            return (80 + 155 * (normal @ ball_render._LIGHT).clip(0, 1))[:, None]
        if self.mode == "depth":
            points = center - self.eye + self.radius[name] * normal
            camera_z = points @ self.view[2, :3]
            return (255 - 207 * ((camera_z - self.near) / (self.far - self.near)).clip(0, 1))[:, None]
        return super()._shade(name, center, rotation, normal, ray)


class _ComplexShot:
    def __init__(self, world, mode):
        if mode not in ("opencv", "flat", "depth"):
            raise ValueError(f"Complex worlds do not support CPU mode {mode}")
        self.geometry = Geometry(world)
        self.mode = mode
        self.palette = np.array([[225]*3] + [o["color"] for o in self.geometry.objects], np.uint8)

    def frame(self, index):
        labels, z, _ = self.geometry.project(index)
        if self.mode == "depth":
            near, far = self.geometry.near, self.geometry.far
            depth = np.zeros(z.shape, np.uint8)
            hit = labels != 0
            depth[hit] = 255 - 207 * ((z[hit] - near) / (far - near)).clip(0, 1)
            return np.repeat(depth[..., None], 3, axis=2)
        if self.mode == "flat":
            return self.palette[labels]
        import cv2

        frame = np.full((*labels.shape, 3), 225, np.uint8)
        for label, color in enumerate(self.palette[1:], 1):
            mask = (labels == label).astype(np.uint8)
            contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(frame, contours, -1, color.tolist(), cv2.FILLED)
        return frame


def _write(world_path, mode, output):
    world = json.loads(world_path.read_text(encoding="utf-8"))
    shot = (_ComplexShot(world, mode) if world.get("suite") == "complex"
            else _Shot(world, mode, world_path.parent))
    output.parent.mkdir(parents=True, exist_ok=True)
    with video_writer(output, world["width"], world["height"], world["fps"]) as write:
        for index in range(world["frames"]):
            write(shot.frame(index))


def render(world_path: Path, mode: str, output: Path) -> None:
    """Encode a single variant. Use another installed interpreter if cv2 is isolated."""
    if mode not in MODES:
        raise ValueError(f"Unknown CPU render mode {mode!r}")
    if mode == "opencv":
        try:
            import cv2  # noqa: F401
        except ImportError:
            root = Path(__file__).resolve().parents[2]
            python = os.environ.get("OPENCV_PYTHON") or next(
                (p for p in (root / ".venv-sglang/bin/python", root / ".venv-genesis/bin/python")
                 if p.is_file()), None)
            if not python:
                raise RuntimeError("Install opencv-python-headless or set OPENCV_PYTHON") from None
            job = dict(world=world_path.resolve(), output=output.resolve(),
                       ffmpeg=imageio_ffmpeg.get_ffmpeg_exe())
            run_worker(python, "bench.draft_cpu", job, "")
            return
    _write(world_path, mode, output)


if __name__ == "__main__":
    job = json.load(sys.stdin)
    os.environ["IMAGEIO_FFMPEG_EXE"] = job["ffmpeg"]
    _write(Path(job["world"]), "opencv", Path(job["output"]))
