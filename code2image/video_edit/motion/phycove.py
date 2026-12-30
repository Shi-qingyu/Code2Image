"""Run motion edits on PhyCoVE source videos and existing SAM 3 tracks."""

import argparse
from datetime import datetime
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from ... import gpt
from ...bench.phycove_media import check_clip
from ...runtime import write_json
from .. import dataset
from ..cache import digest, read
from .curves import bbox_center
from .data import boxes, load_motion, verify_motion
from .pipeline import run


# Back to front for the layout rasterizer. All instance IDs refer to source SAM tracks.
PRESETS = {
    "picnic_ground_blanket/edit_faster": (
        ("blanket", "orange_b", "orange_a"), ("orange_a",), "orange_a", 2.0),
    "wood_block_rubber_stop/edit_fast_block": (
        ("left_post", "right_post", "yellow_block", "wood_block"),
        ("wood_block", "yellow_block"), "wood_block", 1.5),
    "wall_clock_drop/edit_strong_gravity": (
        ("crate", "clock"), ("clock", "crate"), "clock", 3.0),
}
EXAMPLES = Path(__file__).resolve().parents[3] / "examples" / "motion_phycove"


def _source(case, root):
    folder = root / case.scene
    metadata = read(folder / "frames.json")
    tracks = folder / "tracks.json"
    for stage, path in (("prepare", case.source), ("track", tracks)):
        receipt = folder / ".stages" / f"{stage}.json"
        if receipt.exists():
            record = read(receipt)
            expected = (record["inputs"]["source"] if stage == "prepare"
                        else record["sha256"]["tracks.json"])
            if digest(path) != expected:
                raise ValueError(f"Stale {stage} cache for {path}")
    video = {k: metadata[k] for k in ("width", "height", "fps")}
    video["num_frames"] = len(metadata["frames"])
    if case.name in PRESETS:
        keys, editable, _, _ = PRESETS[case.name]
    else:
        sizes = {}
        for row in read(tracks)["tracks"]:
            if row["status"] == "visible":
                x, y, r, b = row["bbox_px"]
                key = row["id"]
                sizes[key] = max(sizes.get(key, 0), (r - x) * (b - y))
        keys = editable = sorted(sizes, key=sizes.get, reverse=True)
    objects = [dict(id=k, key=k, category=k, editable=k in editable,
                    representation="center_radius" if k in ("orange_a", "orange_b") else "bbox")
               for k in keys]
    return dict(video=video, objects=objects), tracks


def _interactive(instructions, prompt, *, image):
    """Let a coding agent in a terminal inspect the evidence and submit one action per turn."""
    print(prompt, "\n", *image, sep="\n")
    response = input("JSON action or @path/to/edit.py > ").strip()
    if response.startswith("@"):
        response = Path(response[1:]).read_text(encoding="utf-8")
    return response, {"api": "interactive"}


def _measure(case, folder, control):
    source = load_motion(folder / "source_motion.npz")
    target = load_motion(folder / "target_motion.npz")
    info = read(folder / "objects.json")
    report = verify_motion(source, target, info)
    result = dict(changed=list(report["changed"]))
    if not result["changed"]:
        raise ValueError("Empty edit")
    if control:
        clip = check_clip(folder / "control.mp4")
        if clip["size"] != [info["video"]["width"], info["video"]["height"]]:
            raise ValueError("Control resolution differs from source")
        result["control"] = clip
    if case.name in PRESETS:
        _, _, key, requested = PRESETS[case.name]
        a, b = [bbox_center(boxes(m[key])) for m in (source, target)]
        if key == "clock":
            # Fit the projected vertical acceleration before the first crate impact.
            def acceleration(xy, count):
                return 2 * np.polyfit(np.arange(count), xy[:count, 1], 2)[0]
            metric = "early_vertical_acceleration_px_per_frame2"
            before, after = acceleration(a, 8), acceleration(b, 5)
        else:
            metric = "first_step_px"
            before, after = (np.linalg.norm(xy[1] - xy[0]) for xy in (a, b))
        ratio = float(after / before)
        result.update(metric=metric, source=float(before), target=float(after),
                      measured_ratio=ratio, requested_ratio=requested)
        if not np.isfinite(ratio) or not np.isclose(ratio, requested, rtol=.1):
            raise ValueError(f"{metric} ratio {ratio:.3f} outside 10% of {requested}")
    return result


def options(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--all", action="store_true", help="run the full source-annotated replay catalogue")
    p.add_argument("--split", choices=("simulation", "real", "both"), default="both",
                   help="--all defaults to both, --case defaults to simulation")
    p.add_argument("--jobs", type=int, default=8, help="concurrent source scenes with --all")
    p.add_argument("--resume", action="store_true", help="retry incomplete cases in the same --all output")
    p.add_argument("--data", type=Path, default=Path("data/PhyCoVE"))
    p.add_argument("--sources", type=Path, default=Path(
        "outputs/code2video_editing/bottom53_direct/predicted/simulation/sources"),
        help="source cache with <scene>/{frames.json,tracks.json,masks/}")
    p.add_argument("--case", dest="cases", action="append", help="scene/case_id, repeatable")
    p.add_argument("--out", type=Path, help="default outputs/motion_phycove/<mode>-<timestamp>")
    p.add_argument("--mode", choices=("replay", "agent", "interactive"), default="replay",
                   help="replay runs the bundled scripts locally. Agent and interactive edits require Bubblewrap")
    p.add_argument("--control", choices=("layout", "scribble", "none"), default="layout")
    p.add_argument("--max-turns", type=int, default=8)
    p.add_argument("--timeout", type=int, default=60)
    p.add_argument("--samples", type=int, default=12)
    p.add_argument("--gpt-api", choices=("responses", "chat"), default="responses")
    p.add_argument("--gpt-model", default=os.getenv("GPT_MODEL", gpt.DEFAULT_MODEL))
    p.add_argument("--gpt-base-url", default=os.getenv("OPENAI_BASE_URL"))
    p.add_argument("--gpt-effort", default="medium")
    args = p.parse_args(argv)
    if not 8 <= args.samples <= 16 or args.timeout <= 0:
        p.error("Use 8–16 samples and a positive timeout")
    if args.all and (args.mode != "replay" or args.cases or args.jobs < 1):
        p.error("--all uses replay, a positive --jobs and no --case")
    if args.resume and (not args.all or args.out is None):
        p.error("--resume requires --all and --out")
    if args.out is None:
        name = "all" if args.all else args.mode
        args.out = Path("outputs/motion_phycove") / f"{name}-{datetime.now():%Y%m%d-%H%M%S-%f}"
    if not args.all:
        if args.split == "both":
            args.split = "simulation"
        if args.split == "real" and not args.cases:
            p.error("Choose --case or --all for the real split")
        if args.cases and args.mode == "replay":
            from .catalogue import _inventory
            scenes = _inventory(args.split)
            for name in args.cases:
                scene, _, edit = name.partition("/")
                if (scene not in scenes or not edit.startswith("edit_")
                        or edit.removeprefix("edit_") not in scenes[scene][1]):
                    p.error(f"Unknown {args.split} case {name!r}")
    return args


def main(argv=None):
    args = options(argv)
    from .catalogue import _inventory, prepare_case, run_all
    if args.all:
        return run_all(args)
    cases, _ = dataset.select(args.data, args.split, args.cases or list(PRESETS))
    inventory = _inventory(args.split)
    complete = None
    if args.mode == "agent":
        client = gpt.Client(model=args.gpt_model, api=args.gpt_api, base_url=args.gpt_base_url,
                            effort=None if args.gpt_effort == "none" else args.gpt_effort,
                            key_env="CODEX_API" if os.getenv("CODEX_API") else "OPENAI_API_KEY")
        complete = client.complete
    elif args.mode == "interactive":
        complete = _interactive
    control = None if args.control == "none" else args.control
    summary = dict(mode=args.mode, cases={})
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        raise ValueError(f"Select a new run directory, {args.out} already contains files")
    print(f"Writing {args.out}")
    for case in cases:
        folder = args.out / case.name
        print(f"\n[{case.name}] {case.instruction}")
        row = summary["cases"][case.name] = dict(source_video=str(case.source), instruction=case.instruction)
        try:
            annotated = (case.scene in inventory and
                         case.case_id.removeprefix("edit_") in inventory[case.scene][1])
            if case.name in PRESETS or not annotated:
                info, tracks = _source(case, args.sources)
                row["tracks"] = str(tracks)
                inputs = dict(tracking=dict(tracks=tracks, reuse_masks=True))
            else:
                motion, info = prepare_case(args, args.split, case)
                inputs = dict(source_motion=motion)
            # Only the bundled, allowlisted programs run as local project code.
            # Never retry a generated or interactive edit outside Bubblewrap.
            program = None
            if args.mode == "replay":
                program = EXAMPLES / (f"{case.scene}.py" if case.name in PRESETS else "parameterized.py")
                if program.is_symlink() or program.resolve().parent != EXAMPLES:
                    raise ValueError(f"Expected a local bundled edit: {program}")
            run(case.source, case.instruction, info, folder, **inputs,
                program=program, trust_program=program is not None, complete=complete,
                control=control, samples=args.samples,
                timeout=args.timeout, max_turns=args.max_turns)
            row.update(_measure(case, folder, control), status="passed")
            print("Passed", row["changed"], row.get("measured_ratio", ""))
        except (ValueError, KeyError, RuntimeError, OSError, subprocess.CalledProcessError) as exc:
            row.update(status="failed", error=str(exc))
            print(f"Failed {case.name}: {exc}", file=sys.stderr)
        write_json(args.out / "summary.json", summary)
    passed = sum(row["status"] == "passed" for row in summary["cases"].values())
    print(f"\n{passed}/{len(cases)} passed. See {args.out / 'summary.json'}")
    return int(passed != len(cases))


if __name__ == "__main__":
    sys.exit(main())
