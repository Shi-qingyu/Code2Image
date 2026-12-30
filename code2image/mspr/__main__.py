"""Run the standalone physical abstraction prototype on a source clip or saved assets."""

import argparse
import os
from pathlib import Path

from ..video_edit.cache import read
from ..video_edit.gpt_tasks import make_client
from . import perception
from .geometry import Geometry
from .pipeline import run
from .planner import Planner, Replay, observations


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m code2image.mspr", description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--source-video", type=Path, help="96 source frames, 24 fps, 16:9")
    source.add_argument("--source-dir", type=Path, help="Existing source folder with scene_assets.json")
    parser.add_argument("--instruction", required=True)
    parser.add_argument("--out", type=Path, required=True, help="New or empty run directory")
    parser.add_argument("--proposal", type=Path, help="Offline JSON model or sequence in place of GPT")
    parser.add_argument("--render", action="store_true", help="Render registered 3DGS to draft.mp4 on CPU")
    parser.add_argument("--source-colors", action="store_true",
                        help="Sample visible splat colors from registered source keyframes")
    parser.add_argument("--save-model-io", action="store_true",
                        help="Persist each model invocation for review (automatic in batch validation)")
    parser.add_argument("--max-corrections", type=int, choices=range(4), default=3)
    parser.add_argument("--gpt-model", default=os.getenv("GPT_MODEL"))
    parser.add_argument("--gpt-effort", default="medium")
    parser.add_argument("--gpt-api", choices=["responses", "chat"], default="responses")
    parser.add_argument("--gpt-base-url", default=os.getenv("OPENAI_BASE_URL"))
    perception.add_arguments(parser)
    args = parser.parse_args(argv)
    if not args.instruction.strip():
        parser.error("An edit instruction is required")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        parser.error("Use a new or empty output directory")
    client = None if args.proposal else make_client(args)
    path = args.source_dir or out / "source"
    model_io = out / "model_io" if args.save_model_io else None
    if args.source_video:
        perception.prepare(args, path, model_io=model_io)
    print("[mspr] evidence", flush=True)
    scene = read(path / "scene_assets.json")
    geometry = Geometry(path, out)
    grounding = observations(path, args.instruction)
    planner = Replay(args.proposal) if args.proposal else Planner(
        client, geometry, scene, grounding, args.instruction, model_io=model_io)
    report = run(planner, geometry, scene, grounding, instruction=args.instruction,
                 max_corrections=args.max_corrections, render_video=args.render,
                 source_colors=args.source_colors)
    print(f"{report['status']} after {report['corrections']} correction(s). See {out / 'simulation.json'}")


if __name__ == "__main__":
    main()
