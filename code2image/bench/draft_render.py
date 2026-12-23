"""Render a shared world without changing its timing, optics or pose tracks."""

from contextlib import ExitStack, closing
import hashlib
import json
from pathlib import Path
import subprocess
import time

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..runtime import write_json
from ..video import video_writer
from . import draft_blender, draft_cpu, draft_geometry, draft_world
from .experiment import _freeze


PILOT = ("opencv", "three", "workbench", "eevee", "cycles", "depth")
SMOKE = ("flat", "gray", "depth", "textured")


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _three(world_path, output, prefix):
    world = json.loads(world_path.read_text())
    w, h = world["width"], world["height"]
    command = ["node", str(Path(__file__).with_name("draft_three.mjs")), str(world_path), str(prefix)]
    with subprocess.Popen(command, stdout=subprocess.PIPE) as proc:
        with video_writer(output, w, h, world["fps"]) as write:
            for i in range(world["frames"]):
                data = proc.stdout.read(4 * h * w)
                if len(data) != 4 * h * w:
                    raise RuntimeError(f"Incomplete Three.js frame {i}. Check --three-dir and npm dependencies")
                write(np.frombuffer(data, np.uint8).reshape(h, w, 4)[:, :, :3])
        proc.stdout.close()
        if proc.wait():
            raise RuntimeError("Three.js failed")


def verify(path, world):
    with closing(imageio_ffmpeg.read_frames(str(path))) as reader:
        meta = next(reader)
        frames = sum(1 for _ in reader)
    if (tuple(meta["size"]) != (world["width"], world["height"])
            or frames != world["frames"] or meta["fps"] != world["fps"]):
        raise ValueError(f"Draft timeline or canvas mismatch: {path}")


def _ball_probes(world):
    w, h = world["width"], world["height"]
    theta = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    directions = np.stack([np.cos(theta), np.sin(theta)], axis=1)
    probes = {}
    for obj in world["objects"]:
        if obj["shape"] == "sphere":
            xy, r = draft_world.project(world, obj)
            # Bracket the approximate silhouette to tolerate perspective and anti-aliasing.
            offsets = np.array([.82, 1.18])[:, None, None] * directions
            pixels = xy[:, None, None, :] + r[:, None, None, None] * offsets
            probes[obj["id"]] = np.rint(pixels).astype(int).clip([0, 0], [w - 1, h - 1])
    return probes


def alignment(folder, modes):
    """Check contrast across predicted visible silhouettes on the decoded stimuli."""
    world = json.loads((folder / "world.json").read_text())
    w, h = world["width"], world["height"]
    probes = (draft_geometry.boundary_probes(world) if world.get("suite") == "complex"
              else _ball_probes(world))
    results = {}
    for mode in modes:
        stats = {name: [] for name in probes}
        with closing(imageio_ffmpeg.read_frames(str(folder / f"{mode}.mp4"))) as reader:
            next(reader)
            for i, data in enumerate(reader):
                frame = np.frombuffer(data, np.uint8).reshape(h, w, 3)
                for name, locations in probes.items():
                    points = locations[i]
                    if not points.size:
                        continue
                    a, b = frame[points[..., 1], points[..., 0]].astype(np.int16)
                    stats[name].append(float((np.abs(a-b).max(axis=1) >= 20).mean()))
        results[mode] = {name: dict(frames=len(v), mean_contrast_fraction=float(np.mean(v)) if v else None,
                                   low_contrast_frames=sum(x < .5 for x in v))
                         for name, v in stats.items()}
    write_json(folder / "alignment.json", results)
    return results


def checked(folder, mode):
    path = folder / f"{mode}.mp4"
    record = json.loads(path.with_suffix(".json").read_text())
    if record["world_sha256"] != digest(folder / "world.json") or record["sha256"] != digest(path):
        raise ValueError(f"World or draft changed: {path}. Use a fresh --out")
    return record


def render(folder, mode, *, blender, samples, three_dir):
    path = folder / f"{mode}.mp4"
    receipt = path.with_suffix(".json")
    if receipt.exists():
        return checked(folder, mode)
    world_path = folder / "world.json"
    world = json.loads(world_path.read_text())
    tmp = path.with_suffix(".part.mp4")
    start = time.monotonic()
    if mode in draft_blender.ENGINES:
        draft_blender.render(world_path, mode, tmp, blender, samples)
    elif mode == "three":
        _three(world_path, tmp, three_dir)
    elif mode == "static":
        _freeze(folder / "flat.mp4", tmp, world["frames"], world["fps"])
    else:
        draft_cpu.render(world_path, mode, tmp)
    elapsed = time.monotonic() - start
    verify(tmp, world)
    tmp.replace(path)
    info = dict(mode=mode, seconds=elapsed, world_sha256=digest(world_path), sha256=digest(path))
    write_json(receipt, info)
    print(f"{folder.name}/{mode}  {elapsed:.2f}s", flush=True)
    return info


def review(folder, modes):
    """Keep the labelled contact sheet strictly separate from the stimuli."""
    world = json.loads((folder / "world.json").read_text())
    # The original 0.5 s thumbnail precedes all three complex interactions.
    preview_frame = 12
    if world.get("milestones"):
        first, last = world["milestones"][0], world["milestones"][-1]
        events = {m["name"]: m["time"] for m in world["milestones"]}
        preview_time = events.get("tile4_tip", events.get("cap_fall", (first["time"] + last["time"]) / 2))
        preview_frame = round(preview_time * world["fps"])
    width = min(480, max(320, world["width"]))
    height = width * 9 // 16
    cols = 3 if len(modes) in (3, 5, 6, 9) else 2
    size = (cols * width, ((len(modes)+cols-1)//cols) * (height+28))
    font = ImageFont.load_default(size=16)
    with ExitStack() as stack:
        readers = []
        for mode in modes:
            reader = stack.enter_context(closing(imageio_ffmpeg.read_frames(str(folder / f"{mode}.mp4"),
                                                 input_params=["-threads", "1"])))
            next(reader)
            readers.append(reader)
        tmp = folder / "review.part.mp4"
        write = stack.enter_context(video_writer(tmp, *size, world["fps"]))
        for i in range(world["frames"]):
            sheet = Image.new("RGB", size, "#101b2c")
            draw = ImageDraw.Draw(sheet)
            for j, (mode, reader) in enumerate(zip(modes, readers)):
                x, y = j % cols * width, j // cols * (height+28)
                image = Image.frombytes("RGB", (world["width"], world["height"]), next(reader))
                sheet.paste(image.resize((width, height), Image.Resampling.LANCZOS), (x, y+28))
                draw.text((x+10, y+5), mode, "#a1ede2", font)
                draw.text((x+width-10, y+5), f"{i/world['fps']:.2f} s", "#f1f4fa", font, anchor="ra")
            write(np.asarray(sheet))
            if i == preview_frame:
                sheet.save(folder / "review.png")
    tmp.replace(folder / "review.mp4")
