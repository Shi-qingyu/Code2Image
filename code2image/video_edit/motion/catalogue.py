"""Batch execution of locally reviewed motion programs with one RGB decode per scene."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np

from ...bench.phycove_media import check_clip
from ...runtime import write_json
from .. import dataset
from ..cache import read
from . import data, observations, plans, tracker
from .agent import Harness
from .gallery import write_gallery
from .phycove import EXAMPLES, PRESETS, _measure, _source
from .render import render_control


REPLAY_VERSION = 2


def _inventory(split):
    if split == "real":
        from .scenes_real import SCENES
        return SCENES
    from . import scenes_a, scenes_b, scenes_c
    return scenes_a.SCENES | scenes_b.SCENES | scenes_c.SCENES


def _cases(args):
    splits = ("simulation", "real") if args.split == "both" else (args.split,)
    grouped = defaultdict(list)
    for split in splits:
        root = args.data / "real" if split == "real" else args.data
        rows = read(root / "benchmark_manifest.json")["edits"]
        names = [e["scene"] + "/" + e["case_id"] for e in rows]
        cases, _ = dataset.select(args.data, split, names)
        for case in cases:
            grouped[split, case.scene].append(case)
    return grouped


def _cache(args, split, scene):
    root = args.sources
    if root.parent.name in ("simulation", "real"):
        root = root.parent.parent / split / root.name
    fallback = Path("outputs/code2video_editing/pilot/predicted") / split / "sources"
    if not (root / scene / "tracks.json").exists() and (fallback / scene / "tracks.json").is_file():
        root = fallback
    return root


def _check(case, folder, info, source, control):
    if case.name in PRESETS:
        return dict(_measure(case, folder, control), validation="preset_metric")
    target = data.load_motion(folder / "target_motion.npz")
    report = data.verify_motion(source, target, info)
    plan = info["edit"]
    start = plan["start"]
    for key, arr in target.items():
        if not np.array_equal(source[key][:start], arr[:start], equal_nan=True):
            raise ValueError(f"{key} changed before the requested onset")
    result = dict(changed=list(report["changed"]), validation="structure_and_timing")
    if plan["operation"] in ("add", "remove"):
        for key in plan["keys"]:
            part = target[key][start:]
            if plan["operation"] == "add":
                if not np.isnan(source[key]).all() or not np.isfinite(part).all():
                    raise ValueError(f"Invalid addition of {key}")
            elif not np.isnan(part).all():
                raise ValueError(f"Incomplete removal of {key}")
        result["validation"] = "object_presence_and_timing"
    if control:
        result["control"] = check_clip(folder / "control.mp4")
        if result["control"]["size"] != [info["video"]["width"], info["video"]["height"]]:
            raise ValueError("Control resolution mismatch")
    return result


def _execute(args, split, case, scene, scratch, paths, indices, video, cache_root):
    specs, bindings, motion, provenance = scene
    if case.name in PRESETS:
        info, tracks = _source(case, cache_root)
        source, masks = tracker.track([], info, scratch / "tracks", tracks=tracks, reuse_masks=True)
        program = EXAMPLES / (case.scene + ".py")
    else:
        source, info = plans.plan(case, specs, bindings, motion, provenance, video)
        masks = None
        program = EXAMPLES / "parameterized.py"
    if program.is_symlink() or program.resolve().parent != EXAMPLES:
        raise ValueError("Only bundled replay scripts may run locally")
    info = data.object_info(info, source.keys())
    data.check_motion(source, info)
    control = None if args.control == "none" else args.control
    dest = args.out / split / case.name
    with TemporaryDirectory(dir=scratch) as tmp:
        root = Path(tmp)
        write_json(root / "objects.json", info)
        write_json(root / "source_indices.json", indices)
        shutil.copyfile(scratch / "source.jpg", root / "source.jpg")
        (root / "instruction.txt").write_text(case.instruction, encoding="utf-8")
        np.savez_compressed(root / "source_motion.npz", **source)
        harness = Harness(root, info, source, paths, masks, args.timeout)
        candidate = harness.evaluate(root, program.read_text("utf-8"), trusted=True)
        candidate.require_consistency()
        np.savez_compressed(root / "target_motion.npz", **candidate.target)
        if control:
            render_control(candidate.target, info, root / "control.mp4", mode=control)
            write_json(root / "dit_request.json", dict(source_video=str(case.source.resolve()),
                       control_video=str((dest / "control.mp4").resolve()), instruction=case.instruction,
                       video=video, control_mode=control))
        details = _check(case, root, info, source, control)
        details["contact_responses"] = candidate.report["causal"]["events"]
        details.update(status="executed" if details["changed"] else "unchanged",
                       operation=info.get("edit", {}).get("operation", "preset"),
                       tracking="sam3" if case.name in PRESETS else
                       ("mixed" if any(v["sam_frames"] for v in provenance.values()) else "keyframes_rgb"))
        dest.mkdir(exist_ok=True, parents=True)
        for p in root.iterdir():
            shutil.copyfile(p, dest / p.name)
        write_json(dest / "result.json", details)
        return details


def _observations(args, split, case, scratch):
    name = case.scene
    specs, bindings = _inventory(split)[name]
    cache = _cache(args, split, name)
    if check_clip(case.source)["size"] != [1280, 720]:
        raise ValueError("Expected PhyCoVE source at 1280x720")
    rgb, paths, indices, video = observations.decode(case.source, scratch, args.samples)
    sam = observations.cached(case.source, cache / name)
    motion, provenance = observations.estimate(rgb, specs, bindings, sam)
    return (specs, bindings, motion, provenance), paths, indices, video, cache


def prepare_case(args, split, case):
    """Use the same source tracks and intervention permissions in single-case agent runs."""
    with TemporaryDirectory(prefix="phycove-tracks-") as temp:
        scene, _, _, video, _ = _observations(args, split, case, Path(temp))
        return plans.plan(case, *scene, video)


def _scene(args, split, cases):
    rows = {}
    with TemporaryDirectory(prefix="phycove-motion-") as temp:
        scratch = Path(temp)
        scene, paths, indices, video, cache = _observations(args, split, cases[0], scratch)
        for case in cases:
            try:
                rows[case.name] = _execute(args, split, case, scene, scratch, paths, indices, video, cache)
            except Exception as e:
                rows[case.name] = dict(status="failed", error=f"{type(e).__name__}: {e}")
    return rows


def _save(args, rows):
    counts = Counter(r["status"] for r in rows.values())
    tmp = args.out / ".summary.tmp"
    write_json(tmp, dict(mode="replay", version=REPLAY_VERSION,
                         split=args.split, control=args.control, counts=dict(counts),
                         cases=rows))
    tmp.replace(args.out / "summary.json")
    return counts


def _delta_stats(source, target):
    """Screen for small pixel changes without conflating removals with small shifts."""
    peak = 0.
    visibility = np.zeros(len(next(iter(source.values()))), dtype=bool)
    moved = np.zeros_like(visibility)
    for key, before in source.items():
        after = target[key]
        observed = np.isfinite(before) & np.isfinite(after)
        delta = np.where(observed, np.abs(after - before), 0)
        peak = max(peak, float(delta.max()))
        visibility |= (np.isfinite(before) != np.isfinite(after)).reshape(len(moved), -1).any(1)
        moved |= (observed & (np.rint(before) != np.rint(after))).reshape(len(moved), -1).any(1)
    return dict(max_coordinate_delta_px=round(peak, 4), visibility_frames=int(visibility.sum()),
                pixel_change_frames=int((moved | visibility).sum()),
                small_change=bool(not visibility.any() and peak < 2))


def _finish(args, rows):
    # Re-read the persisted tracks, including completed cases from a resumed run.
    def inspect(key):
        folder = args.out / key
        source = data.load_motion(folder / "source_motion.npz")
        target = data.load_motion(folder / "target_motion.npz")
        info = read(folder / "objects.json")
        data.check_motion(source, info)
        data.check_motion(target, info, source)
        return _delta_stats(source, target)

    complete = [k for k, row in rows.items() if row["status"] in ("executed", "unchanged")]
    with ThreadPoolExecutor(max_workers=min(8, args.jobs)) as pool:
        for key, stats in zip(complete, pool.map(inspect, complete)):
            rows[key].update(stats)
    counts = _save(args, rows)
    print("Review:", write_gallery(args.out, read(args.out / "summary.json")))
    return counts


def run_all(args):
    groups = _cases(args)
    args.out.mkdir(exist_ok=True, parents=True)
    previous = args.out / "summary.json"
    if any(args.out.iterdir()):
        if not args.resume or not previous.is_file():
            raise ValueError("Choose a new --out or resume a catalogue run with --resume")
        old = read(previous)
        if old.get("version") != REPLAY_VERSION:
            raise ValueError("Incompatible replay version. Choose a new --out for this run.")
        if (old.get("split"), old.get("control")) != (args.split, args.control):
            raise ValueError("Resume requires the original split and control settings")
    rows = {}
    pending = defaultdict(list)
    for (split, scene), cases in groups.items():
        for c in cases:
            key = f"{split}/{c.name}"
            folder = args.out / key
            needed = ["result.json", "objects.json", "edit.py", "source_motion.npz", "target_motion.npz",
                      "report.json", "preview.png", "source.jpg", "source_indices.json", "instruction.txt"]
            if args.control != "none":
                needed += ["control.mp4", "dit_request.json"]
            if args.resume and all((folder / f).is_file() for f in needed):
                rows[key] = read(folder / "result.json")
            else:
                pending[split, scene].append(c)
                rows[key] = dict(status="pending")
    _save(args, rows)
    print(f"Writing {len(rows)} cases to {args.out} with {args.jobs} workers")
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures = {pool.submit(_scene, args, split, cases): (split, cases)
                   for (split, _), cases in pending.items()}
        for job in as_completed(futures):
            split, cases = futures[job]
            try:
                results = job.result()
            except Exception as e:
                results = {c.name: dict(status="failed", error=f"{type(e).__name__}: {e}") for c in cases}
            for name, result in results.items():
                rows[f"{split}/{name}"] = result
                if result["status"] != "executed":
                    print(f"{split}/{name}", result.get("error", result["status"]))
            counts = _save(args, rows)
            print(f"[{len(rows)-counts['pending']}/{len(rows)}] {split}/{cases[0].scene}  "
                  f"{counts['failed']} failed, {counts['unchanged']} unchanged", flush=True)
    counts = _finish(args, rows)
    print(dict(counts), args.out / "summary.json")
    return int(bool(counts["failed"] or counts["pending"]))
