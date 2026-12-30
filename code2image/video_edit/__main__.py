"""Run PhyCoVE video editing with reconstructed or parametric 3D assets."""

import argparse
import math
from collections import defaultdict
from copy import copy
import os
from pathlib import Path
import sys

from ..bench import inference
from ..segmentation import DEFAULT_SAM3
from . import dataset, primitives
from .pipeline import Pipeline, STAGES

ROOT = Path(__file__).resolve().parents[2]
QWEN = ROOT.parents[1] / "reward_model/VideoReward/checkpoints/Qwen/Qwen3.8-27B"


def options(argv=None):
    p = argparse.ArgumentParser(prog="python -m code2image.video_edit", description=__doc__,
                                epilog="For 2D motion editing use python -m code2image.video_edit motion --help")
    p.add_argument("action", choices=["run"])
    p.add_argument("--data", type=Path, default=Path("data/PhyCoVE"))
    p.add_argument("--out", type=Path)
    p.add_argument("--workflow", choices=["direct", "fitted", "focused"],
                   help="focused composites local simulations over the source, direct simulates the whole scene, "
                        "fitted uses dense poses and replay")
    p.add_argument("--reuse-direct-run", type=Path, metavar="SPLIT_DIR",
                   help="read existing sources/ and cases/ through the edit stage in a separate direct run")
    p.add_argument("--calibrated-presets", action=argparse.BooleanOptionalAction, default=True,
                   help="use available source-specific camera and collision calibrations in focused mode")
    p.add_argument("--mode", choices=["predicted"], default="predicted")
    p.add_argument("--split", choices=["simulation", "real", "both"], default="simulation")
    p.add_argument("--case", action="append", help="scene/case_id, prefix with split/ for --split both")
    p.add_argument("--worker-mode", choices=["auto", "resident", "isolated"], default="auto",
                   help="auto keeps models loaded for multi-source focused batches")
    p.add_argument("--scene-workers", type=int, default=0, metavar="N",
                   help="max concurrent focused source pipelines (0 chooses from GPU layout)")
    p.add_argument("--source-video", type=Path, help="standalone 16:9 clip with 96 frames at 24 fps")
    p.add_argument("--instruction", action="append", help="edit for --source-video, repeatable")
    p.add_argument("--start-at", choices=STAGES, default="prepare")
    p.add_argument("--stop-after", choices=STAGES)
    p.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True,
                   help="reuse complete, matching stages (default on)")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--qwen-model", type=Path, default=os.getenv("VLM_MODEL", QWEN))
    p.add_argument("--qwen-python", default=os.getenv("VLM_PYTHON", ROOT / ".venv-qwen-image/bin/python"))
    p.add_argument("--qwen-devices")
    p.add_argument("--sam3-model", type=Path, default=os.getenv("SAM3_MODEL", DEFAULT_SAM3))
    p.add_argument("--sam3-python", default=os.getenv("SAM3_PYTHON", ROOT / ".venv-sam3-gpu/bin/python"))
    p.add_argument("--sam3-devices")
    p.add_argument("--gpt-model", default=os.getenv("GPT_MODEL"))
    p.add_argument("--gpt-effort", default="medium")
    p.add_argument("--gpt-api", choices=["responses", "chat"], default="responses")
    p.add_argument("--gpt-base-url", default=os.getenv("OPENAI_BASE_URL"))
    p.add_argument("--repairs", type=int, default=1, help="additional format repairs per request")
    p.add_argument("--reviews", type=int, default=2,
                   help="extra evidence requests and, with --with-reviews, review retries")
    p.add_argument("--with-reviews", action="store_true",
                   help="enable GPT replay and draft reviews, rejection and repair (default off)")
    assets = p.add_argument_group("Asset generation and draft rendering")
    assets.add_argument("--asset-mode", choices=primitives.MODES, default="sam3d",
                        help="sam3d (default), single primitives or compound shapes for rigid and MPM bodies")
    assets.add_argument("--primitive-fov-y", type=float, default=36., help="vertical field of view, degrees")
    assets.add_argument("--primitive-pitch", type=float, default=12., help="camera downward angle, degrees")
    assets.add_argument("--primitive-camera-height", type=float, help="metres above the ground plane")
    assets.add_argument("--sam3d-python", default=os.getenv("SAM3D_PYTHON", ROOT / ".venv-sam3d/bin/python"))
    assets.add_argument("--sam3d-repo", type=Path,
                        default=os.getenv("SAM3D_REPO", ROOT / "third_party/sam-3d-objects"))
    assets.add_argument("--sam3d-config", type=Path, default=os.getenv("SAM3D_CONFIG"))
    assets.add_argument("--sam3d-device")
    assets.add_argument("--width", type=int, default=640, help="16:9 draft width, multiple of 32")
    physics = p.add_argument_group("M4/M5 inverse physics and counterfactual edits")
    physics.add_argument("--genesis-python", default=os.getenv("GENESIS_PYTHON", ROOT / ".venv-genesis/bin/python"))
    physics.add_argument("--genesis-device")
    physics.add_argument("--backend", choices=["cpu", "gpu"], default="gpu", help="Genesis only")
    physics.add_argument("--substeps", type=int, default=16)
    physics.add_argument("--particle-size", type=float, default=.01, help="MPM particle spacing in meters")
    physics.add_argument("--grid-density", type=inference.positive, default=64, help="MPM cells per meter")
    physics.add_argument("--mpm-bounds", nargs=6, type=float, metavar=("X0","Y0","Z0","X1","Y1","Z1"),
                         help="MPM domain in meters, default fit to the scene with padding")
    physics.add_argument("--fit-trials", type=int, default=12, help="Genesis evaluations per fit round")
    physics.add_argument("--skip-replay-check", action="store_true",
                         help="with --with-reviews, continue past M4 rejection but keep M5 review")
    physics.add_argument("--max-contact-error", type=float, default=2., help="source contact tolerance in frames")
    physics.add_argument("--max-center-error", type=float, default=.03, help="fraction of image diagonal")
    refine = p.add_argument_group("H3 refinement")
    refine.add_argument("--draft-root", type=Path,
                        help="published DIR/scene/case_id.mp4 files for --start-at refine")
    refine.add_argument("--h3-baseline-root", type=Path, default=ROOT / "outputs/h3_phycove",
                        help="include DIR/split/scene/case_id/edited.mp4 in comparisons when available")
    refine.add_argument("--noise-mode", choices=("global", "none"), default="global",
                        help="initialize from the noised draft (default) or run legacy dual references")
    refine.add_argument("--noise-strength", type=float,
                        help="target video sigma in (0, 1), default 0.8 for focused and 0.5 otherwise")
    refine.add_argument("--noise-schedule", choices=("exact", "nearest"),
                        help="start at the requested sigma or the closest original H3 grid point")
    refine.add_argument("--request-only", action="store_true",
                        help="prepare and validate source + draft H3 requests without starting H3")
    refine.add_argument("--pe-samples", type=int, default=12, help="paired frames per clip for Qwen")
    refine.add_argument("--pe-devices", help="Qwen PE GPU IDs (default first two H3 devices)")
    inference.add_h3_options(p)
    # At shift=12, sigma=0.5 leaves only 4 updates on the standard 50-step grid.
    p.set_defaults(steps=None)
    args = p.parse_args(argv)
    procedural = args.asset_mode != "sam3d"
    if args.workflow is None:
        args.workflow = "direct" if procedural else "fitted"
    if args.scene_workers < 0:
        p.error("--scene-workers cannot be negative")
    if args.workflow != "focused" and (args.worker_mode == "resident" or args.scene_workers):
        p.error("Resident scheduling requires --workflow focused")
    if args.worker_mode == "isolated" and args.scene_workers > 1:
        p.error("--worker-mode isolated is sequential")
    if args.split == "both":
        if (args.workflow != "focused" or args.noise_mode != "global" or args.source_video
                or args.reuse_direct_run or args.draft_root or not args.case):
            p.error("--split both requires focused global mode with split-qualified benchmark cases")
        if any(name.partition("/")[0] not in ("simulation", "real") or name.count("/") != 2
               for name in args.case):
            p.error("Use --case simulation/scene/case_id or --case real/scene/case_id")
    if procedural and args.workflow != "direct":
        p.error("primitive and compound assets require --workflow direct")
    if not (0 < args.primitive_fov_y < 180 and -90 <= args.primitive_pitch <= 90):
        p.error("Expected 0 < primitive FOV < 180 and pitch in [-90,90]")
    if args.primitive_camera_height is not None and not 0 < args.primitive_camera_height < math.inf:
        p.error("Expected a positive finite camera height")
    if args.source_video is not None or args.instruction:
        if args.source_video is None or not args.instruction or args.case:
            p.error("Use --source-video together with --instruction, separately from --case")
        args.source_video = args.source_video.expanduser().resolve()
        args.split = "custom"
    if args.out is None:
        name = "pilot" if args.workflow == "fitted" else args.workflow
        args.out = Path("outputs/code2video_editing") / (f"{name}_{args.asset_mode}" if procedural else name)
    if args.steps is None:
        args.steps = 200 if args.noise_mode == "global" else 50
    if args.stop_after is None:
        args.stop_after = "refine" if args.start_at == "refine" or args.workflow != "fitted" else "scene"
    focused = args.workflow == "focused"
    if args.reuse_direct_run is not None:
        args.reuse_direct_run = args.reuse_direct_run.expanduser().resolve()
        if not focused or args.start_at not in ("prepare", "render") or args.stop_after not in ("render", "refine"):
            p.error("--reuse-direct-run requires --workflow focused and renders from a frozen edit")
        if (args.out / args.mode / args.split).expanduser().resolve().is_relative_to(args.reuse_direct_run):
            p.error("--out must be separate from the read-only --reuse-direct-run")
    if focused and "simulate" in (args.start_at, args.stop_after):
        p.error("focused combines local simulation and compositing in the render stage")
    if args.workflow in ("direct", "focused"):
        if args.with_reviews or args.skip_replay_check:
            p.error("Replay reviews require --workflow fitted")
        if {args.start_at, args.stop_after} & {"pose", "fit", "replay"}:
            p.error("Use keyframes or program in direct mode. Dense pose, fit and replay require --workflow fitted")
    elif "keyframes" in (args.start_at, args.stop_after):
        p.error("keyframes requires --workflow direct")
    if args.draft_root is not None:
        if args.start_at != "refine":
            p.error("--draft-root requires --start-at refine")
        args.draft_root = args.draft_root.expanduser().resolve()
    args.devices = [s.strip() for s in args.devices.split(",") if s.strip()]
    first = args.devices[0] if args.devices else "0"
    args.device_overrides = {}
    for field in ("qwen_devices", "sam3_devices", "sam3d_device", "genesis_device"):
        supplied = getattr(args, field)
        if supplied is not None:
            args.device_overrides[field] = supplied
        else:
            setattr(args, field, first)
    args.pe_devices = args.pe_devices or ",".join(args.devices[:2])
    if args.request_only and (args.stop_after != "refine" or args.noise_mode != "global"):
        p.error("--request-only requires --stop-after refine and --noise-mode global")
    if args.noise_mode == "global":
        args.noise_schedule = args.noise_schedule or ("exact" if focused else "nearest")
        if args.noise_strength is None:
            args.noise_strength = 0.8 if focused else 0.5
        if not 0 < args.noise_strength < 1 or args.steps < 2:
            p.error("global requires 0 < --noise-strength < 1 and --steps >= 2")
        if args.stop_after == "refine" and args.ref2va_url:
            p.error("global requires the local draft-init H3 pipeline. Remove --ref2va-url "
                    "or explicitly select --noise-mode none for legacy dual references")
    elif args.noise_strength is not None or args.noise_schedule is not None:
        p.error("--noise-strength and --noise-schedule require --noise-mode global")
    if args.stop_after == "refine" and not args.request_only and not args.ref2va_url and (
            not args.devices or len(set(args.devices)) != len(args.devices) or len(args.devices) % args.tp):
        p.error("local H3 requires distinct --devices with a count divisible by --tp")
    if not 2 <= args.pe_samples <= 96:
        p.error("--pe-samples must be between 2 and 96")
    if min(args.seed, args.repairs, args.reviews) < 0:
        p.error("seed, repairs and reviews must be nonnegative")
    if args.width <= 0 or args.width % 32 or min(args.fit_trials, args.substeps) <= 0:
        p.error("width must be a positive multiple of 32 and trials and substeps positive")
    if not math.isfinite(args.particle_size) or args.particle_size <= 0:
        p.error("--particle-size must be finite and positive")
    if args.mpm_bounds:
        low, high = args.mpm_bounds[:3], args.mpm_bounds[3:]
        if not all(map(math.isfinite, args.mpm_bounds)) or any(a >= b for a, b in zip(low, high)):
            p.error("--mpm-bounds requires finite lower < upper on every axis")
        args.mpm_bounds = [low, high]
    if not (0 <= args.max_contact_error <= 96 and 0 <= args.max_center_error <= 1):
        p.error("invalid contact/center error tolerance")
    if STAGES.index(args.start_at) > STAGES.index(args.stop_after):
        p.error("--start-at must precede or equal --stop-after")
    for key in ("data", "out", "qwen_model", "sam3_model", "sam3d_repo", "h3_baseline_root"):
        setattr(args, key, getattr(args, key).expanduser().resolve())
    args.sam3d_config = (args.sam3d_config or args.sam3d_repo / "checkpoints/hf/pipeline.yaml").expanduser().resolve()
    return args


def _sources(args):
    if args.source_video is None:
        cases, counts = dataset.select(args.data, args.split, args.case)
    else:
        cases = dataset.custom(args.source_video, args.instruction)
        counts = dict(sources=1, edits=len(cases))
    groups = defaultdict(list)
    for case in cases:
        groups[case.scene].append(case)
    print(f"{args.split}: {counts['sources']} sources, {counts['edits']} edits. "
          f"Selected {len(groups)} sources, {len(cases)} edits.", flush=True)
    if args.workflow == "focused" and args.start_at != "refine":
        print("Focused workflow: local contacts and source-preserving compositing.", flush=True)
    elif args.workflow == "direct" and args.start_at != "refine":
        print(f"Direct workflow: shared {args.asset_mode} assets and initial state, one simulation per edit.",
              flush=True)
    elif STAGES.index(args.stop_after) >= STAGES.index("fit") and args.start_at != "refine":
        print("Replay and draft reviews: " + ("enabled" if args.with_reviews else
              "off (replay metrics are diagnostic only)"), flush=True)
    return groups


def _splits(args):
    if args.split != "both":
        return [args]
    grouped = defaultdict(list)
    for name in args.case:
        split, case = name.split("/", 1)
        grouped[split].append(case)
    result = []
    for split, names in grouped.items():
        part = copy(args)
        part.split, part.case = split, names
        result.append(part)
    return result


def run(args):
    from . import batch

    # Validate every case up front. Only successful drafts enter the shared H3 run.
    sources = [(part, _sources(part)) for part in _splits(args)]
    pipelines = [Pipeline(part, group) for part, groups in sources for group in groups.values()]
    if args.start_at != "refine":
        batch.generate(args, pipelines)
    failed = any(p.failed or p.invalid_intents for p in pipelines)
    if args.stop_after == "refine":
        from . import refine

        ready = []
        for part, _ in sources:
            published = [
                case for p in pipelines if p.args is part
                for case in (p.cases if args.dry_run or args.start_at == "refine" else p.published)
            ]
            if published:
                ready.append((part, published))
        try:
            if len(ready) == 1:
                refine.run(*ready[0])
            elif ready:
                refine.run_splits(args, ready)
        except Exception as exc:
            print(f"refine: {exc}", file=sys.stderr)
            failed = True
    return int(failed)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["motion"]:
        from .motion.__main__ import main as motion_main

        return motion_main(argv[1:])
    try:
        return run(options(argv))
    except (OSError, ValueError, KeyError) as exc:
        print(f"video_edit: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
