"""Standalone prompt/scene → physical Gaussian draft → MiniMax-H3 inference."""

from contextlib import contextmanager
from functools import partial
import json
import os
from pathlib import Path

from PIL import Image

from . import coding, planner, reconstruction, sam3d_backend, vlm_worker
from .bench import h3
from .bench.inference import add_h3_options, generate_video, local_service, positive, server
from .pipeline import prepare_clouds, run, write_json
from .scene import parse_scene


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
LOCAL_PLANNER = Path("/mnt/geminihzceph/public/model/Qwen3-VL-8B-Instruct")


def add_options(commands, *, full=False):
    if full:
        parser = commands.add_parser("full", help="image and prompt to a single physics-guided H3 video")
        parser.add_argument("--check", action="store_true",
                            help="check selected local runtimes and model paths without inference")
    else:
        parser = commands.add_parser("baseline", help="render physical drafts and refine with H3")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--scene", type=Path, action="append", help="scene JSON instead of VLM planning")
    source.add_argument("--draft", type=Path, action="append", help="existing draft MP4 for H3")
    parser.add_argument("--prompt", help="plan a new scene, or override the H3 caption for an input")
    parser.add_argument("--image", type=Path, help="image for planning, reconstruction and H3")
    stop = parser.add_mutually_exclusive_group()
    stop.add_argument("--masks-only", action="store_true",
                      help="save masks without SAM 3D weights, simulation or H3")
    stop.add_argument("--draft-only", action="store_true",
                      help="save the draft and H3 request without starting H3")
    parser.add_argument("--asset", action="append", default=[], metavar="ID=PATH")
    parser.add_argument("--samples", type=positive, default=4096)
    parser.add_argument("--seconds", type=int, choices=range(4, 16), default=5)
    parser.add_argument("--seed", type=int, help="defaults to scene seed or 7")
    parser.add_argument("--out", type=Path,
                        default=Path("outputs/full_inference" if full else "outputs/baseline_h3"))
    parser.add_argument("--planner-url", default=os.getenv("PLANNER_URL") if full else None,
                        help="use an existing chat API, including /v1")
    parser.add_argument("--planner-model", default=os.getenv("PLANNER_MODEL"),
                        help="local model path or model ID for the selected chat API")
    parser.add_argument("--planner-port", type=int, default=30020)
    parser.add_argument("--planner-tp", type=positive, help="tensor parallel size for local Qwen")
    parser.add_argument("--planner-sglang", default=os.getenv("PLANNER_SGLANG_BIN"),
                        help="optional separate SGLang executable for local planning")
    coding.add_options(parser)
    reconstruction.add_options(parser)
    add_h3_options(parser)
    if full:
        parser.set_defaults(ref2va_url=os.getenv("REF2VA_URL"))


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def has_weights(directory):
    """Avoid starting a model with an incomplete download on the shared mount."""
    index = directory / "model.safetensors.index.json"
    if not index.is_file():
        return any(p.is_file() and p.stat().st_size for p in directory.glob("*.safetensors"))
    try:
        shards = set(_read(index)["weight_map"].values())
        return bool(shards) and all((directory / name).is_file() and (directory / name).stat().st_size
                                    for name in shards)
    except (OSError, ValueError, KeyError, AttributeError, TypeError):
        return False


def planner_settings(args):
    """Prefer local Instruct weights, ignoring empty shared mount points."""
    model = args.planner_model
    if coding.local_transformers(args):
        return model or str(LOCAL_PLANNER.with_name("Qwen2.5-VL-3B-Instruct")), 1
    if not model and not args.planner_url:
        for directory in (LOCAL_PLANNER, LOCAL_PLANNER.with_name("Qwen3-VL-30B-A3B-Instruct")):
            if (directory / "config.json").is_file() and has_weights(directory):
                model = str(directory)
                break
    model = model or "Qwen/Qwen3-VL-8B-Instruct"
    tp = args.planner_tp or (2 if "30B-A3B" in model and len(args.devices) >= 2 else 1)
    if not args.planner_url and tp > len(args.devices):
        raise ValueError("--planner-tp exceeds the number of selected devices")
    return model, tp


def plan_scene(args):
    if args.sam3d and not (args.masks_only or args.sam3d_cloud):
        sam3d_backend.installation(args.sam3d_repo, args.sam3d_config, args.sam3d_python)
    seed = 7 if args.seed is None else args.seed
    if coding.plans_scene(args) or args.coding_agent == "vlm":
        with _coding_backend(args, seed) as complete:
            data, info = coding.plan_scene(args, seed, complete)
    else:
        with _vlm_service(args) as (model, served, url):
            data, info = planner.plan(args.prompt, served, url, image=args.image, seed=seed,
                                      sam3d=args.sam3d)
            info["model"] = model
    write_json(args.out / "planned.json", data)
    write_json(args.out / "planned.usage.json", info)
    return data


@contextmanager
def _vlm_service(args):
    model, tp = planner_settings(args)
    if args.planner_url:
        yield model, model, args.planner_url
        return
    # Release GPU memory between planning, SAM 3D, control synthesis and H3.
    command = [args.planner_sglang or args.sglang, "serve", "--model-path", model,
               "--tp-size", str(tp), "--served-model-name", "scene-planner",
               "--host", "127.0.0.1", "--port", str(args.planner_port)]
    with local_service(args, "planner", command, args.devices[:tp], args.planner_port) as url:
        yield model, "scene-planner", url + "/v1"


@contextmanager
def _coding_backend(args, seed):
    if args.coding_agent != "vlm":
        yield args.gpt_client.complete if args.gpt_client else None
    elif coding.local_transformers(args):
        model, _ = planner_settings(args)
        yield partial(vlm_worker.complete, model=model, python=args.vlm_python, seed=seed,
                      device=args.devices[0] if args.devices else "", timeout=args.coding_timeout)
    else:
        with _vlm_service(args) as (model, served, url):
            def complete(instructions, prompt, *, image):
                text, info = planner.complete(instructions, prompt, model=served, base_url=url,
                                              seed=seed, image=image, timeout=args.coding_timeout)
                return text, dict(info, model=model, api="chat")
            yield complete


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


def inputs(args):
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
        yield "prompt", plan_scene(args), None
    else:
        for name in ("bounce", "roll"):
            yield name, _demo(name, (args.frames - 1) / 24), None


def prepare_options(args, assets):
    if args.masks_only and (not args.sam3d or args.sam3d_cloud or assets):
        raise ValueError("--masks-only requires --sam3d without cached clouds or assets")
    if args.sam3d and (not args.image or args.draft or len(args.scene or []) > 1):
        raise ValueError("--sam3d needs --image and either --prompt or a single --scene")
    if not args.sam3d and (args.mask or args.sam3d_cloud):
        raise ValueError("--mask and --sam3d-cloud require --sam3d")
    if args.image:
        if not (args.prompt or args.scene or args.draft):
            raise ValueError("--image needs --prompt, --scene or --draft")
        args.image = args.image.resolve(strict=True)
        with Image.open(args.image) as image:
            if image.format not in ("PNG", "JPEG", "WEBP"):
                raise ValueError("use a PNG, JPEG or WebP reference")
            image.verify()
    if args.draft and assets:
        raise ValueError("--asset applies to scenes, not an already rendered draft")
    args.devices = [x.strip() for x in args.devices.split(",") if x.strip()]
    coding.configure(args)
    local_planning = args.prompt and not (args.draft or args.scene or args.planner_url
                                          or coding.plans_scene(args) or coding.local_transformers(args))
    local_h3 = not (args.masks_only or args.draft_only or args.ref2va_url)
    if not args.devices and (local_planning or local_h3):
        raise ValueError("local inference requires CUDA_VISIBLE_DEVICES or --devices")
    if len(set(args.devices)) != len(args.devices):
        raise ValueError("duplicate GPU ids")
    if local_h3 and len(args.devices) % args.tp:
        raise ValueError("--tp must divide the number of GPUs")
    args.out = args.out.resolve()
    # Allow four extra alignment frames (124 at 5 s) up to H3's 15 s reference limit.
    args.frames = min(args.seconds * 24 + 4, 15 * 24)


def prepare_job(args, name, data, reference, folder, assets, *, progress=None):
    """Prepare one physical reference and the corresponding H3 generation arguments."""
    caption = args.prompt or data.get("prompt", "")
    if not args.masks_only and (not isinstance(caption, str) or not caption.strip()):
        raise ValueError(f"{name} needs a scene prompt or --prompt for H3")
    seed = data.get("seed", 7) if args.seed is None else args.seed
    if reference is None:
        data.update(prompt=caption, seed=seed, width=512, height=288,
                    fps=24, frames=args.frames)
        if args.sam3d:
            prepared = reconstruction.build_scene(args, data, folder, assets, progress=progress)
            if prepared is None:
                print(f"Mask index: {folder / 'masks/index.json'}", flush=True)
                return
            scene, bound = prepared
        else:
            scene, bound = parse_scene(data), assets
        if progress and (args.coding_agent or args.program):
            progress("coding" if args.coding_agent else "program")
        clouds = prepare_clouds(scene, ("hybrid",), args.samples, bound) if args.coding_agent else None
        with _coding_backend(args, seed) as complete:
            program = coding.prepare_program(args, scene, folder, clouds=clouds, complete=complete)
        if progress:
            progress("rendering")
        print(f"Rendering {name} on CPU", flush=True)
        run(scene, folder, modes=("hybrid",), samples=args.samples, assets=bound, program=program,
            clouds=clouds)
        reference = folder / "hybrid.mp4"
    target = folder / "final.mp4"
    if reference in (target.resolve(), target.with_suffix(".part.mp4").resolve()):
        raise ValueError("choose a different --out to avoid replacing the input video")
    return dict(model=args.model, caption=caption, seed=seed, seconds=args.seconds,
                steps=args.steps, reference=reference, image_reference=args.image)


def run_baseline(args, assets):
    prepare_options(args, assets)
    args.out.mkdir(parents=True, exist_ok=True)
    jobs = {}
    shots = list(inputs(args))
    if len({name for name, _, _ in shots}) != len(shots):
        raise ValueError("input names collide. Use distinct file stems or separate output directories")
    for name, data, reference in shots:
        folder = args.out / name
        folder.mkdir(parents=True, exist_ok=True)
        params = prepare_job(args, name, data, reference, folder, assets)
        if params is None:
            return
        jobs[folder / "final.mp4"] = params

    if args.draft_only:
        for target, params in jobs.items():
            write_json(target.with_suffix(".request.json"), h3.payload(**params))
            print(f"Draft ready: {params['reference']}", flush=True)
        return

    # Both example shots share a single 8-GPU Ref2VA deployment.
    with server(args, "ref2va") as url:
        for target, params in jobs.items():
            print(f"H3 Ref2VA: {params['reference']} -> {target}", flush=True)
            generate_video(args, url, target, params)
            print(f"Saved {target}", flush=True)
