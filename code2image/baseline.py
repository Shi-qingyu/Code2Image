"""Standalone prompt/scene → physical Gaussian draft → MiniMax-H3 inference."""

import json
import os
from pathlib import Path

from .bench.inference import add_h3_options, generate_video, local_service, positive, server
from .pipeline import run, write_json
from .planner import plan
from .scene import parse_scene


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
LOCAL_PLANNER = Path("/mnt/geminihzceph/public/model/Qwen3-VL-8B-Instruct")


def add_options(commands):
    parser = commands.add_parser("baseline", help="render physical drafts and refine with H3")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--scene", type=Path, action="append", help="scene JSON, repeatable")
    source.add_argument("--draft", type=Path, action="append", help="existing draft MP4, repeatable")
    parser.add_argument("--prompt", help="plan a new scene, or override the H3 caption for an input")
    parser.add_argument("--image", type=Path, help="optional image for prompt-to-scene planning")
    parser.add_argument("--asset", action="append", default=[], metavar="ID=PATH")
    parser.add_argument("--samples", type=positive, default=4096)
    parser.add_argument("--seconds", type=int, choices=range(4, 16), default=5)
    parser.add_argument("--seed", type=int, help="defaults to scene seed or 7")
    parser.add_argument("--out", type=Path, default=Path("outputs/baseline_h3"))
    parser.add_argument("--planner-url", help="use an existing chat API, including /v1")
    parser.add_argument("--planner-model", default=os.getenv("PLANNER_MODEL"),
                        help="local model path or model ID for the selected chat API")
    parser.add_argument("--planner-port", type=int, default=30020)
    add_h3_options(parser)


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _plan_scene(args):
    seed = 7 if args.seed is None else args.seed
    model = args.planner_model or "Qwen/Qwen3-VL-8B-Instruct"
    if args.planner_url:
        data, info = plan(args.prompt, model, args.planner_url, image=args.image, seed=seed)
    else:
        # Release the planner's GPU before loading the distributed video model.
        if not args.planner_model and LOCAL_PLANNER.is_dir():
            model = str(LOCAL_PLANNER)
        command = [args.sglang, "serve", "--model-path", model,
                   "--served-model-name", "scene-planner", "--host", "127.0.0.1",
                   "--port", str(args.planner_port)]
        with local_service(args, "planner", command, args.devices[:1], args.planner_port) as url:
            data, info = plan(args.prompt, "scene-planner", url + "/v1",
                              image=args.image, seed=seed)
        info["model"] = model
    write_json(args.out / "planned.json", data)
    write_json(args.out / "planned.usage.json", info)
    return data


def _demo(name, duration):
    """Keep the short CPU demos in frame for the longer H3 shot."""
    data = _read(EXAMPLES / f"{name}.json")
    ball = data["objects"][0]
    radius = ball["gaussians"][0]["scale"][0]
    if name == "roll":
        speed = 0.94 / duration
        ball["angular_velocity"] = [0, speed / radius, 0]
    else:
        speed = 1.36 / duration
        ball["angular_velocity"] = [0, speed / (2 * radius), 0.6]
    ball["initial_velocity"] = [speed, 0, 0]
    return data


def _inputs(args):
    if args.draft:
        for path in args.draft:
            path = path.resolve(strict=True)
            sidecar = path.parent / "manifest.json"
            meta = _read(sidecar) if sidecar.is_file() else {}
            name = path.parent.name if path.stem == "hybrid" else path.stem
            yield name, meta, path
    elif args.scene:
        for path in args.scene:
            yield path.stem, _read(path), None
    elif args.prompt:
        yield "prompt", _plan_scene(args), None
    else:
        for name in ("bounce", "roll"):
            yield name, _demo(name, (args.frames - 1) / 24), None


def run_baseline(args, assets):
    if args.image and (not args.prompt or args.scene or args.draft):
        raise ValueError("--image requires a text prompt without --scene or --draft")
    if args.draft and assets:
        raise ValueError("--asset applies to scenes, not an already rendered draft")
    args.devices = [x.strip() for x in args.devices.split(",") if x.strip()]
    local_planning = args.prompt and not (args.draft or args.scene or args.planner_url)
    if not args.devices and (local_planning or not args.ref2va_url):
        raise ValueError("local inference requires CUDA_VISIBLE_DEVICES or --devices")
    if len(set(args.devices)) != len(args.devices):
        raise ValueError("duplicate GPU ids")
    if not args.ref2va_url and len(args.devices) % args.tp:
        raise ValueError("--tp must divide the number of GPUs")
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    # Keep four extra reference frames for H3's temporal alignment (124 at 5 s).
    args.frames = args.seconds * 24 + 4
    jobs = {}
    inputs = list(_inputs(args))
    if len({name for name, _, _ in inputs}) != len(inputs):
        raise ValueError("input names collide. Use distinct file stems or separate output directories")
    for name, data, reference in inputs:
        folder = args.out / name
        folder.mkdir(parents=True, exist_ok=True)
        caption = args.prompt or data.get("prompt")
        if not caption or not caption.strip():
            raise ValueError(f"{name} needs a scene prompt or --prompt for H3")
        seed = data.get("seed", 7) if args.seed is None else args.seed
        if reference is None:
            data.update(prompt=caption, seed=seed, width=512, height=288,
                        fps=24, frames=args.frames)
            print(f"Rendering {name} on CPU", flush=True)
            run(parse_scene(data), folder, modes=("hybrid",), samples=args.samples, assets=assets)
            reference = folder / "hybrid.mp4"
        target = folder / "final.mp4"
        if target == reference:
            raise ValueError("choose a different --out to avoid replacing the input video")
        jobs[target] = dict(model=args.model, caption=caption, seed=seed, seconds=args.seconds,
                            steps=args.steps, reference=reference)

    # Both example shots share a single 8-GPU Ref2VA deployment.
    with server(args, "ref2va") as url:
        for target, params in jobs.items():
            print(f"H3 Ref2VA: {params['reference']} -> {target}", flush=True)
            generate_video(args, url, target, params)
            print(f"Saved {target}", flush=True)
