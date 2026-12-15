"""Freeze a VideoPhy prompt list and render one reference per prompt."""

from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
import csv
import hashlib
import io
import json
from pathlib import Path
from urllib.request import urlopen

import imageio_ffmpeg
import numpy as np

from ..pipeline import run, write_json
from ..planner import plan
from ..scene import parse_scene
from ..video import video_writer
from . import rigid
from .h3 import REFERENCE_PREFIX

DATA_URL = ("https://huggingface.co/datasets/videophysics/videophy_test_public/"
            "resolve/main/videophy_test_public.csv")
# Indices below are ordinals in the ordered unique captions, not CSV row numbers.
CSV_HASH = "15bf81d7f188c0c8fb6f5a122d811ce8ff5b4acb4a9b96ce5eb15aa03ca38a7d"


def captions(path, subset):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(DATA_URL, timeout=90) as response:
            raw = response.read()
        path.write_bytes(raw)
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != CSV_HASH:
        raise ValueError(f"VideoPhy CSV revision changed at {path}. "
                         "Use the original file to preserve the prompt-to-scene mapping.")
    unique = {}
    for row in csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))):
        unique.setdefault(row["caption"], row["states_of_matter"])
    return [{"id": idx, "caption": text, "category": category}
            for idx, (text, category) in enumerate(unique.items())
            if subset == "test" or (subset == "solid" and category == "solid_solid")
            or (subset == "rigid8" and idx in rigid.IDS)]


def make_plan(args):
    tasks = captions(args.csv, args.subset)[:args.limit]
    if not tasks or len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0:
        raise ValueError("need tasks and distinct nonnegative seeds")
    if args.subset != "rigid8" and not (args.planner_model or args.scene_dir):
        raise ValueError("beyond rigid8, supply --planner-model or --scene-dir")
    return {
        "benchmark": "VideoPhy-1", "csv_sha256": CSV_HASH, "subset": args.subset,
        "tasks": tasks, "seeds": args.seeds, "arms": ["h3", "guided"] + (
            [] if args.no_static else ["static"]),
        "model": args.model, "steps": args.steps, "seconds": 5, "fps": 24, "frames": 124,
        "reference_prefix": REFERENCE_PREFIX, "samples": args.samples,
        "planner_model": args.planner_model, "planner_seed": 7,
        "scene_dir": str(args.scene_dir.resolve()) if args.scene_dir else None,
    }


def save_plan(out, spec):
    out.mkdir(parents=True, exist_ok=True)
    path = out / "plan.json"
    if path.exists() and json.loads(path.read_text("utf-8")) != spec:
        raise ValueError(f"existing plan differs at {path}. Select a new --out directory")
    write_json(path, spec)


def reference_dir(out, task):
    return out / f"vp{task['id']:03d}"


def _freeze(source, target, frames, fps):
    with closing(imageio_ffmpeg.read_frames(str(source))) as reader:
        w, h = next(reader)["size"]
        image = np.frombuffer(next(reader), dtype=np.uint8).reshape(h, w, 3)
    tmp = target.with_suffix(".part.mp4")
    with video_writer(tmp, w, h, fps) as write:
        for _ in range(frames):
            write(image)
    tmp.replace(target)


def _prepare_one(out, task, spec, planner_url):
    folder = reference_dir(out, task)
    folder.mkdir(parents=True, exist_ok=True)
    src = folder / "input.json"
    video = folder / "hybrid.mp4"
    if not src.exists():
        if spec["scene_dir"]:
            path = Path(spec["scene_dir"]) / f"vp{task['id']:03d}.json"
            data = json.loads(path.read_text("utf-8"))
        elif spec["planner_model"]:
            data, info = plan(task["caption"], spec["planner_model"], planner_url,
                              seed=spec["planner_seed"])
            write_json(folder / "usage.json", info)
        else:
            data = rigid.scene_for(task["id"])
        data.update(prompt=task["caption"], frames=spec["frames"], fps=spec["fps"],
                    width=448, height=252, seed=spec["planner_seed"])
        parse_scene(data)
        write_json(src, data)
    if not (video.is_file() and (folder / "manifest.json").is_file()):
        print(f"Rendering {folder.name}: {task['caption']}", flush=True)
        scene = parse_scene(json.loads(src.read_text("utf-8")))
        run(scene, folder, modes=("hybrid",), samples=spec["samples"])
    still = folder / "frozen.mp4"
    if "static" in spec["arms"] and (not still.exists() or still.stat().st_mtime < video.stat().st_mtime):
        _freeze(video, still, spec["frames"], spec["fps"])


def prepare(out, spec, workers, planner_url):
    with ProcessPoolExecutor(max_workers=min(workers, len(spec["tasks"]))) as pool:
        jobs = [pool.submit(_prepare_one, out, task, spec, planner_url) for task in spec["tasks"]]
        for job in jobs:
            job.result()


def rows(out, spec):
    """Draft is deterministic and scored once. Each H3 arm has the same seed list."""
    for task in spec["tasks"]:
        folder = reference_dir(out, task)
        draft = folder / "hybrid.mp4"
        yield dict(task, arm="draft", seed=None, video=str(draft), reference=None)
        for seed in spec["seeds"]:
            for arm in spec["arms"]:
                reference = {"h3": None, "guided": str(draft),
                             "static": str(folder / "frozen.mp4")}[arm]
                yield dict(task, arm=arm, seed=seed, reference=reference,
                           video=str(folder / f"{arm}_s{seed}.mp4"))
