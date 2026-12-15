"""Command-line driver for the paired physics benchmark."""

import argparse
import json
import os
from pathlib import Path
import shlex
import sys

from . import experiment, h3, inference
from .inference import positive
from .report import score


def options():
    parser = argparse.ArgumentParser(prog="python -m code2image.bench")
    parser.add_argument("stage", nargs="?", default="all",
                        choices=["plan", "prepare", "infer", "score", "all"])
    parser.add_argument("--out", type=Path, default=Path("outputs/videophy_rigid8"))
    parser.add_argument("--csv", type=Path, default=Path("outputs/videophy_test_public.csv"))
    parser.add_argument("--subset", choices=["rigid8", "solid", "test"], default="rigid8")
    parser.add_argument("--limit", type=positive)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--no-static", action="store_true", help="omit the static Ref2VA control")
    parser.add_argument("--samples", type=positive, default=1536)
    parser.add_argument("--workers", type=positive, default=4, help="CPU reference renderers")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--planner-model", help="OpenAI-compatible scene planner model")
    source.add_argument("--scene-dir", type=Path, help="precomputed vpNNN.json scenes")
    parser.add_argument("--planner-url", default="http://127.0.0.1:8000/v1")

    gpu = inference.add_h3_options(parser)
    gpu.add_argument("--t2va-url", help="use an already running T2VA service (no /v1)")

    judge = parser.add_argument_group("VideoCon-Physics")
    judge.add_argument("--videophy-repo", type=Path,
                       default=os.getenv("VIDEOPHY_REPO", "third_party/videophy"))
    judge.add_argument("--checkpoint", type=Path,
                       default=os.getenv("VIDEOPHY_CKPT", "models/videocon_physics"))
    judge.add_argument("--judge-python", default=os.getenv("VIDEOPHY_PYTHON",
                                                           ".venv-videophy/bin/python"))
    judge.add_argument("--batch-size", type=positive, default=1)
    args = parser.parse_args()
    args.out = args.out.resolve()
    args.devices = [x.strip() for x in args.devices.split(",") if x.strip()]
    if args.stage == "plan" and not args.devices:
        args.devices = list(map(str, range(8)))
    if not args.devices and args.stage != "prepare" and not (
            args.stage == "infer" and args.t2va_url and args.ref2va_url):
        parser.error("no visible devices. Set --devices or CUDA_VISIBLE_DEVICES")
    if len(set(args.devices)) != len(args.devices):
        parser.error("duplicate GPU ids")
    args.videophy_repo = args.videophy_repo.resolve()
    args.checkpoint = args.checkpoint.resolve()
    if "/" in args.judge_python:
        # Preserve the virtualenv interpreter path even if it is a symlink.
        args.judge_python = os.path.abspath(args.judge_python)
    return args


def main():
    args = options()
    if args.stage == "score":
        spec = json.loads((args.out / "plan.json").read_text("utf-8"))
    else:
        spec = experiment.make_plan(args)
    rows = list(experiment.rows(args.out, spec))
    if args.stage == "plan":
        for variant, url in (("fl2va", args.t2va_url), ("ref2va", args.ref2va_url)):
            print(url or shlex.join(inference.server_command(args, variant)))
        for row in rows:
            if row["arm"] != "draft":
                row["payload"] = h3.payload(**inference.request(row, spec))
        print(json.dumps(rows, ensure_ascii=False, indent=2))
        return
    if args.stage != "score":
        experiment.save_plan(args.out, spec)
        experiment.prepare(args.out, spec, args.workers, args.planner_url)
    if args.stage in ("infer", "all"):
        inference.generate(args, spec, rows)
    if args.stage in ("score", "all"):
        score(args, spec, rows)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as exc:
        sys.exit(f"VideoPhy: {exc}")
