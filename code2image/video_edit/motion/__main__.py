"""Edit 2D tracks with an image-conditioned Python agent or replay a saved program."""

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from ... import gpt, segmentation
from ...bench import inference
from .pipeline import run


def options(argv=None):
    p = argparse.ArgumentParser(prog="python -m code2image.video_edit motion", description=__doc__)
    p.add_argument("--source-video", type=Path, help="video or RGB directory (video.sample_indices for sparse frames)")
    p.add_argument("--objects", type=Path, required=True, help="JSON with video and objects, optional key and editable per instance")
    p.add_argument("--instruction", required=True)
    p.add_argument("--out", type=Path, required=True, help="new or empty run directory")
    inputs = p.add_mutually_exclusive_group()
    inputs.add_argument("--source-motion", type=Path, help="NPZ with a floating track for each object key")
    inputs.add_argument("--tracks", type=Path, help="existing video_edit SAM 3 tracks.json")
    p.add_argument("--masks", type=Path, help="directory of key/00000.png binary masks")
    tracking = p.add_argument_group("Tracking when --source-motion is omitted")
    tracking.add_argument("--device", default="cuda")
    tracking.add_argument("--sam3-model", type=Path, default=os.getenv("SAM3_MODEL", segmentation.DEFAULT_SAM3),
                          help="SAM 3 uses bbox_px and frame_index for circle / box objects")
    tracking.add_argument("--sam3-python", default=os.getenv("SAM3_PYTHON"))
    tracking.add_argument("--cotracker-repo", type=Path, help="local CoTracker3 checkout")
    tracking.add_argument("--cotracker-checkpoint", type=Path, help="offline checkpoint for keypoints_px queries")
    agent = p.add_argument_group("Coding agent")
    agent.add_argument("--program", type=Path, help="replay a Python edit without a VLM")
    agent.add_argument("--trust-program", action="store_true",
                       help="only for your own reviewed --program file, skip Bubblewrap isolation")
    agent.add_argument("--samples", type=int, default=12, help="8 to 16 source observations")
    agent.add_argument("--max-turns", type=int, default=8, help="total queries, edit submissions and reviews")
    agent.add_argument("--timeout", type=int, default=30, help="wall time in seconds per edit execution")
    agent.add_argument("--gpt-model", default=os.getenv("GPT_MODEL", gpt.DEFAULT_MODEL))
    agent.add_argument("--gpt-api", choices=["responses", "chat"], default="responses")
    agent.add_argument("--gpt-base-url", default=os.getenv("OPENAI_BASE_URL"))
    agent.add_argument("--gpt-effort", default="medium", help="use 'none' to omit the reasoning parameter")
    agent.add_argument("--key-env", default="CODEX_API" if os.getenv("CODEX_API") else "OPENAI_API_KEY")
    p.add_argument("--control", choices=["layout", "scribble", "none"], default="layout")
    p.add_argument("--h3", action="store_true", help="use source and control as dual MiniMax-H3 references")
    p.add_argument("--seed", type=int, default=42)
    inference.add_h3_options(p)
    args = p.parse_args(argv)
    if args.trust_program and args.program is None:
        p.error("--trust-program requires --program")
    if not args.program and not args.source_video:
        p.error("Provide --source-video for the visual coding agent")
    if args.ref2va_url and not args.h3:
        p.error("--ref2va-url requires --h3")
    return args


def _h3(args, video):
    """H3 takes the source appearance and motion guide as two video references."""
    seconds = video["num_frames"] / video["fps"]
    if not math.isclose(seconds, round(seconds), abs_tol=.001) or not 4 <= round(seconds) <= 15:
        raise ValueError("The H3 adapter expects an integral duration of 4–15 seconds")
    if video["width"] * 9 != video["height"] * 16:
        raise ValueError("The H3 adapter targets 16:9 video")
    args.devices = [x.strip() for x in args.devices.split(",") if x.strip()]

    def generate(source, control, instruction, output):
        params = dict(
            model=args.model, seed=args.seed, seconds=round(seconds), steps=args.steps,
            source_reference=source, reference=control,
            caption=("The second video is a sparse control drawing. Render all objects with "
                     "the original appearance and background. Omit all guides, lines and markers.\n"
                     + instruction),
        )
        with inference.server(args, "ref2va") as url:
            inference.generate_video(args, url, output, params)

    return generate


def main(argv=None):
    args = options(argv)
    try:
        objects = json.loads(args.objects.read_text(encoding="utf-8"))
        tracking = None
        if args.source_motion is None:
            tracking = dict(
                tracks=args.tracks, device=args.device, sam_model=args.sam3_model,
                sam_python=args.sam3_python or segmentation.default_python(args.device),
                cotracker_repo=args.cotracker_repo, cotracker_checkpoint=args.cotracker_checkpoint,
            )
        complete = None
        if args.program is None:
            complete = gpt.Client(model=args.gpt_model, api=args.gpt_api, base_url=args.gpt_base_url,
                                  effort=None if args.gpt_effort == "none" else args.gpt_effort,
                                  key_env=args.key_env).complete
        run(args.source_video, args.instruction, objects, args.out, source_motion=args.source_motion,
            masks=args.masks, complete=complete, program=args.program, trust_program=args.trust_program,
            samples=args.samples, max_turns=args.max_turns, timeout=args.timeout, tracking=tracking,
            control=None if args.control == "none" else args.control,
            dit=_h3(args, objects["video"]) if args.h3 else None)
        print(args.out / "target_motion.npz")
        return 0
    except (OSError, ValueError, RuntimeError, KeyError, subprocess.CalledProcessError) as exc:
        print(f"motion: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
