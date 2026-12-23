"""Enumerate original video inputs once, independent of the number of edit tasks."""

from collections.abc import Sequence
import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re


BENCHMARKS = ("phycove", "phyeditbench", "nrvbench", "egoeditbench")
_EGO_CONTROLS = {"pose to video", "depth to video", "sketch to video"}


@dataclass(frozen=True)
class VideoSource:
    benchmark: str
    split: str
    sample_id: str
    video: Path


def _rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def _phycove(folder):
    for split, root in (("simulation", folder), ("real", folder / "real")):
        manifest = json.loads((root / "benchmark_manifest.json").read_text(encoding="utf-8"))
        for row in manifest["sources"]:
            yield VideoSource("phycove", split, row["scene"], root / row["video"])


def _phyeditbench(folder):
    # A clip can lack meta.json and names like apple.mp4 occur in multiple categories.
    root = folder / "videos"
    for video in sorted(root.rglob("*")):
        if video.suffix.lower() != ".mp4" or not video.is_file():
            continue
        relative = video.relative_to(root).as_posix()
        slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", video.stem).strip("_")[:80] or "clip"
        tag = hashlib.sha256(relative.encode()).hexdigest()[:12]
        yield VideoSource("phyeditbench", "real", f"{slug}-{tag}", video)


def _nrvbench(folder):
    for split, name in (("main", "NR_Benchmark_data_v1"), ("dev", "NR_Benchmark_data")):
        root = folder / name
        for row in _rows(root / "metadata.csv"):
            video = root / row["video_path"]
            yield VideoSource("nrvbench", split, video.stem, video)


def _egoeditbench(folder, include_controls):
    ann = folder / "annotation"
    # Prefer the local tables that omit the upstream 48-byte, undecodable pose clip.
    prefix = "valid_" if (ann / "valid_egoeditbench_data_table.csv").is_file() else ""
    tasks = {}
    for row in _rows(ann / f"{prefix}egoeditbench_edits_table.csv"):
        tasks.setdefault(row["source_data_id"], set()).add(row["edit_task"].strip().lower())
    for row in _rows(ann / f"{prefix}egoeditbench_data_table.csv"):
        key = row["data_id"]
        if key not in tasks:
            continue
        # "video to depth" takes RGB as input. Only the reverse direction takes a map.
        control = tasks[key] <= _EGO_CONTROLS
        if control and not include_controls:
            continue
        # Both the original S3 URLs and the local CSV end with the same filename.
        video = folder / "videos" / Path(row["data_url"]).name
        if not prefix and video.stat().st_size <= 48:
            continue
        yield VideoSource("egoeditbench", "controls" if control else "rgb", key, video)


def load_sources(data_root: Path, benchmarks: Sequence[str] = BENCHMARKS, *,
                 include_ego_controls: bool = False) -> list[VideoSource]:
    """Use stable release order and one entry per source path, never edited targets."""
    root = Path(data_root).expanduser().resolve()
    readers = {
        "phycove": _phycove(root / "PhyCoVE"),
        "phyeditbench": _phyeditbench(root / "PhyEditBench"),
        "nrvbench": _nrvbench(root / "NRVBench"),
        "egoeditbench": _egoeditbench(root / "EgoEditBench", include_ego_controls),
    }
    videos = {}
    keys = set()
    for name in dict.fromkeys(benchmarks):
        if name not in readers:
            raise ValueError(f"Unknown video benchmark: {name!r}")
        before = len(videos)
        for source in readers[name]:
            if source.video in videos:
                continue
            key = (source.benchmark, source.split, source.sample_id)
            if key in keys or not re.fullmatch(r"[a-zA-Z0-9_-]+", source.sample_id):
                raise ValueError(f"Duplicate or unsafe video source ID: {key}")
            keys.add(key)
            videos[source.video] = source
        if len(videos) == before:
            raise ValueError(f"No source videos for {name} under {root}")
    return list(videos.values())
