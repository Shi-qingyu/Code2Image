"""CLI for optional VLM planning and reproducible local rendering."""

import argparse
import json
from pathlib import Path

from . import baseline, coding, full, genesis_pipeline
from .pipeline import MODES, run, write_json
from .planner import plan
from .scene import parse_scene
from .score import score_video


def _paths(items, option="--asset"):
    assets = {}
    for item in items:
        name, sep, path = item.partition("=")
        if not sep or not name or not path or name in assets:
            raise ValueError(f"use {option} ID=PATH once per object")
        if option != "--mask" and Path(path).suffix.lower() not in (".ply", ".npz"):
            raise ValueError("expected a 3DGS .ply or .npz asset")
        assets[name] = Path(path)
    return assets


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m code2image")
    commands = parser.add_subparsers(dest="action", required=True)
    baseline.add_options(commands)
    baseline.add_options(commands, full=True)
    genesis_pipeline.add_options(commands.add_parser(
        "genesis", help="Qwen → SAM 3D → Genesis rigid/MPM → gsplat → H3 Ref2VA"))
    render = commands.add_parser("run", help="simulate a scene and render drafts on CPU")
    render.add_argument("scene", type=Path, help="scene JSON")
    render.add_argument("--out", type=Path, required=True)
    render.add_argument("--modes", nargs="+", choices=MODES, default=["hybrid"])
    render.add_argument("--asset", action="append", metavar="ID=PATH", default=[],
                        help="object-local 3DGS .ply or .npz, repeatable")
    render.add_argument("--samples", type=int, default=4096,
                        help="approximate splats on the largest part per procedural object")
    render.add_argument("--compare-spin", metavar="ID", help="pair with a no-spin simulation")
    render.add_argument("--program", type=Path, help="replay a saved physics program without GPT")

    score = commands.add_parser("score", help="track the roll demo's marker in decoded video")
    score.add_argument("run_dir", type=Path, help="folder with scene.json and trajectory.npz")
    score.add_argument("--video", type=Path, help="one aligned video, defaults to all draft modes")
    score.add_argument("--object", default="basketball")
    score.add_argument("--out", type=Path, help="optional result JSON")

    predict = commands.add_parser("plan", help="call an OpenAI-compatible chat model")
    predict.add_argument("--prompt", required=True)
    predict.add_argument("--model", required=True)
    predict.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    predict.add_argument("--image", type=Path, help="optional reference sent to the model")
    predict.add_argument("--template", type=Path, help="change dynamics only on this fixed scene")
    predict.add_argument("--seed", type=int, help="defaults to the template seed or 0")
    predict.add_argument("--out", type=Path, required=True, help="output scene JSON")
    args = parser.parse_args(argv)
    try:
        if args.action in ("baseline", "full"):
            args.mask = _paths(args.mask, "--mask")
            args.sam3d_cloud = _paths(args.sam3d_cloud, "--sam3d-cloud")
            args.asset = _paths(args.asset)
            execute = full.run_full if args.action == "full" else baseline.run_baseline
            execute(args, args.asset)
        elif args.action == "genesis":
            args.mask = _paths(args.mask, "--mask")
            genesis_pipeline.run(args)
        elif args.action == "score":
            if args.video:
                paths = {str(args.video): args.video}
            else:
                manifest = json.loads((args.run_dir / "manifest.json").read_text("utf-8"))
                paths = {k: args.run_dir / v for k, v in manifest["videos"].items()}
            results = {k: score_video(args.run_dir, path, args.object) for k, path in paths.items()}
            print(json.dumps(results, indent=2))
            if args.out:
                args.out.parent.mkdir(parents=True, exist_ok=True)
                write_json(args.out, results)
        elif args.action == "plan":
            template = json.loads(args.template.read_text("utf-8")) if args.template else None
            scene, info = plan(args.prompt, args.model, args.base_url,
                               image=args.image, template=template, seed=args.seed)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            write_json(args.out, scene)
            write_json(args.out.with_suffix(".usage.json"), info)
            print(args.out)
        else:
            scene = parse_scene(json.loads(args.scene.read_text("utf-8")))
            program = coding.load_program(args.program, scene) if args.program else None
            manifest = run(scene, args.out, modes=args.modes, assets=_paths(args.asset),
                           samples=args.samples, compare_spin=args.compare_spin, program=program)
            if "spin_test" in manifest:
                print(json.dumps(manifest["spin_test"], indent=2))
            print(args.out / "manifest.json")
    except (ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
