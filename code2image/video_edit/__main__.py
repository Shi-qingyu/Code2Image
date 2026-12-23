"""Run M1 of the PhyCoVE video editing pilot, through source scene planning."""

import argparse
from collections import defaultdict
import os
from pathlib import Path
import sys

from ..segmentation import DEFAULT_SAM3
from . import dataset
from .pipeline import Pipeline, STAGES

ROOT = Path(__file__).resolve().parents[2]
QWEN = ROOT.parents[1] / "reward_model/VideoReward/checkpoints/Qwen/Qwen3.8-27B"


def options(argv=None):
    p = argparse.ArgumentParser(prog="python -m code2image.video_edit", description=__doc__)
    p.add_argument("action", choices=["run"])
    p.add_argument("--data", type=Path, default=Path("data/PhyCoVE"))
    p.add_argument("--out", type=Path, default=Path("outputs/code2video_editing/pilot"))
    p.add_argument("--mode", choices=["predicted"], default="predicted")
    p.add_argument("--split", choices=["simulation", "real"], default="simulation")
    p.add_argument("--case", action="append", help="scene/case_id, repeatable")
    p.add_argument("--start-at", choices=STAGES, default="prepare")
    p.add_argument("--stop-after", choices=STAGES, default="scene")
    p.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True,
                   help="reuse complete, matching stages (default on)")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--qwen-model", type=Path, default=os.getenv("VLM_MODEL", QWEN))
    p.add_argument("--qwen-python", default=os.getenv("VLM_PYTHON", ROOT / ".venv-qwen-image/bin/python"))
    devices = os.getenv("CUDA_VISIBLE_DEVICES", "0,1").split(",")
    p.add_argument("--qwen-devices", default=devices[0])
    p.add_argument("--sam3-model", type=Path, default=os.getenv("SAM3_MODEL", DEFAULT_SAM3))
    p.add_argument("--sam3-python", default=os.getenv("SAM3_PYTHON", ROOT / ".venv-sam3-gpu/bin/python"))
    p.add_argument("--sam3-devices", default=devices[0])
    p.add_argument("--gpt-model", default=os.getenv("GPT_MODEL"))
    p.add_argument("--gpt-effort", default="medium")
    p.add_argument("--gpt-api", choices=["responses", "chat"], default="responses")
    p.add_argument("--gpt-base-url", default=os.getenv("OPENAI_BASE_URL"))
    p.add_argument("--repairs", type=int, default=1, help="additional format repairs per request")
    p.add_argument("--reviews", type=int, default=2, help="additional source observation rounds")
    args = p.parse_args(argv)
    if min(args.seed, args.repairs, args.reviews) < 0:
        p.error("seed, repairs and reviews must be nonnegative")
    if STAGES.index(args.start_at) > STAGES.index(args.stop_after):
        p.error("--start-at must precede or equal --stop-after")
    for key in ("data", "out", "qwen_model", "sam3_model"):
        setattr(args, key, getattr(args, key).expanduser().resolve())
    return args


def run(args):
    cases, counts = dataset.select(args.data, args.split, args.case)
    groups = defaultdict(list)
    for case in cases:
        groups[case.scene].append(case)
    print(f"{args.split}: {counts['sources']} sources, {counts['edits']} edits. "
          f"Selected {len(groups)} sources, {len(cases)} edits.", flush=True)
    failed = False
    for group in groups.values():
        pipeline = Pipeline(args, group)
        try:
            pipeline.run()
        except Exception as exc:
            print(f"{group[0].scene}: {exc}", file=sys.stderr)
            failed = True
        failed |= pipeline.failed
    return int(failed)


def main(argv=None):
    try:
        return run(options(argv))
    except (OSError, ValueError, KeyError) as exc:
        print(f"video_edit: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
