"""Stage boundaries for the text/image to physics-guided video workflow.

All heavy models, Genesis and gsplat run in separate interpreters. Files under
--out are the handoff between stages. Edit image_prompt.txt then resume at image,
plan.json then resume at reconstruct, or physics.phys then resume at simulate.
The compiled script is regenerated from the restricted source on every simulation.
"""

import json
import os
from pathlib import Path
import shutil
import subprocess

import imageio_ffmpeg
from PIL import Image, ImageOps

from . import genesis_planning, genesis_program, gpt, sam3d_backend, segmentation
from .bench import h3
from .bench.inference import add_h3_options, generate_video, positive, server
from .pipeline import write_json
from .runtime import run_worker, worker_environment


ROOT = Path(__file__).resolve().parents[1]
VLM = ROOT.parents[1] / "reward_model/VideoReward/checkpoints/Qwen/Qwen3.8-27B"
QWEN = "/mnt/geminihzceph/public/model/Qwen-Image-2.1"
STAGES = ("rewrite", "image", "plan", "reconstruct", "program", "simulate", "render", "video")
DEFAULTS = dict(prompt=None, seed=42, seconds=5, width=1024, fps=24, backend="gpu",
                substeps=16, particle_size=0.01, grid_density=64, mpm_bounds=None, neighbors=8)


def _python(name, default):
    prefix = Path(os.environ.get(name + "_ENV") or ROOT / default).expanduser()
    return os.environ.get(name + "_PYTHON") or str(prefix / "bin/python")


def add_options(parser):
    parser.add_argument("--prompt", help="original video prompt, required on first run")
    first_frame = parser.add_mutually_exclusive_group()
    first_frame.add_argument("--image", type=Path, help="skip prompt rewriting and use this first frame")
    first_frame.add_argument("--image-prompt", help="override the first-frame prompt and skip VLM rewriting")
    parser.add_argument("--out", type=Path, default=Path("outputs/genesis"))
    parser.add_argument("--seconds", type=int, choices=range(4, 16), help="default 5")
    parser.add_argument("--fps", type=positive, help="reference frames per second (default 24)")
    parser.add_argument("--width", type=positive, help="16:9 draft width, multiple of 32 (default 1024)")
    parser.add_argument("--seed", type=int, help="default 42")
    parser.add_argument("--start-at", choices=STAGES, default="rewrite",
                        help="reuse earlier stages from --out. Start at image to use edited image_prompt.txt")
    end = parser.add_mutually_exclusive_group()
    end.add_argument("--stop-after", choices=STAGES, default="video")
    end.add_argument("--draft-only", dest="stop_after", action="store_const", const="render",
                     help="save the reference and H3 request without starting H3")
    add_model_options(parser)
    add_h3_options(parser)
    parser.set_defaults(tp=None)


def add_model_options(parser, *, batch=False):
    """Model choices shared with the multi-GPU benchmark runner."""
    image = parser.add_argument_group("Qwen-Image-2.1")
    image.add_argument("--qwen-model", default=os.getenv("QWEN_IMAGE_MODEL", QWEN))
    image.add_argument("--qwen-python", default=_python("QWEN_IMAGE", ".venv-qwen-image"))
    image.add_argument("--image-steps", type=positive, default=40)
    image.add_argument("--cpu-offload", action="store_true")

    vlm = parser.add_argument_group("First-frame prompting, scene understanding and physics generation")
    vlm.add_argument("--vlm-backend", choices=("qwen", "gpt"), default="qwen",
                     help="default qwen. GPT sends the prompt, reference image and scene data to the API")
    vlm.add_argument("--vlm-model", help=f"Qwen checkpoint (VLM_MODEL) or GPT model ID "
                     f"(OPENAI_MODEL, default {gpt.DEFAULT_MODEL})")
    vlm.add_argument("--vlm-api", choices=("responses", "chat"),
                     help="GPT API format (default responses)")
    vlm.add_argument("--vlm-effort", choices=("low", "medium", "high", "xhigh"),
                     help="optional GPT reasoning effort, omitted by default")
    vlm.add_argument("--vlm-python", default=os.getenv("VLM_PYTHON"),
                     help="default is the Qwen image environment")
    if not batch:
        vlm.add_argument("--vlm-devices", help="comma-separated GPU IDs, default first two of --devices")
    vlm.add_argument("--vlm-url", help="API root ending in /v1. GPT uses OPENAI_BASE_URL by default. "
                     "For Qwen, providing this option selects a Chat Completions server")
    vlm.add_argument("--vlm-timeout", type=positive, default=1200)
    vlm.add_argument("--repairs", type=int, default=1, help="extra attempts on malformed VLM answers")
    if not batch:
        vlm.add_argument("--plan", type=Path, help="scene JSON in place of VLM scene understanding")
        vlm.add_argument("--program", type=Path, help="restricted .phys source in place of VLM physics generation")

    sam = parser.add_argument_group("SAM 3 masks and SAM 3D Objects")
    if not batch:
        sam.add_argument("--mask", action="append", default=[], metavar="ID=PATH",
                         help="override one instance mask, repeatable")
        sam.add_argument("--background", type=Path, help="clean plate aligned to the original image")
    sam.add_argument("--sam3-model", default=os.getenv("SAM3_MODEL", str(segmentation.DEFAULT_SAM3)))
    sam.add_argument("--sam3-python", default=os.getenv("SAM3_PYTHON"))
    sam.add_argument("--sam3d-python", default=_python("SAM3D", ".venv-sam3d"))
    sam.add_argument("--sam3d-repo", default=os.getenv("SAM3D_REPO", ROOT / "third_party/sam-3d-objects"))
    sam.add_argument("--sam3d-config", default=os.getenv("SAM3D_CONFIG"))

    physics = parser.add_argument_group("Genesis")
    physics.add_argument("--genesis-python", default=_python("GENESIS", ".venv-genesis"))
    physics.add_argument("--backend", choices=["gpu", "cpu"], help="Genesis backend only (default gpu)")
    physics.add_argument("--substeps", type=positive, help="minimum physics ticks per frame (default 16)")
    physics.add_argument("--particle-size", type=float, help="MPM particle size in meters (default .01)")
    physics.add_argument("--grid-density", type=positive, help="MPM cells per meter (default 64)")
    physics.add_argument("--mpm-bounds", nargs=6, type=float, metavar=("X0", "Y0", "Z0", "X1", "Y1", "Z1"),
                         help="MPM simulation domain, by default fit to the initial scene with margin")

    render = parser.add_argument_group("3D Gaussian motion and gsplat")
    render.add_argument("--neighbors", type=positive, help="MPM skinning neighbors (default 8)")
    render.add_argument("--controls", action="store_true", help="export per-frame masks, depth and forward flow")
    render.add_argument("--save-gaussians", action="store_true", help="export world Gaussian sequence (large)")
    if not batch:
        render.add_argument("--camera", type=Path,
                            help="fixed-view JSON with OpenCV view [4,4], K [3,3] and aligned background path")


def _configure_vlm(args, stages):
    # Only explicit GPT selection can send an image using OPENAI_API_KEY.
    # Replaying saved artifacts needs no credentials, even when resuming a GPT job.
    if args.vlm_backend == "qwen":
        if args.vlm_api or args.vlm_effort:
            raise ValueError("--vlm-api and --vlm-effort require --vlm-backend gpt")
        args.vlm_model = args.vlm_model or os.getenv("VLM_MODEL") or str(VLM)
        return
    if (("rewrite" in stages and args.image_prompt is None)
            or ("plan" in stages and not args.plan)
            or ("program" in stages and not args.program)):
        args.gpt_client = gpt.Client(
            model=args.vlm_model or os.getenv("OPENAI_MODEL") or gpt.DEFAULT_MODEL,
            api=args.vlm_api or "responses", base_url=args.vlm_url, timeout=args.vlm_timeout,
            effort=args.vlm_effort)
        args.vlm_model = args.gpt_client.model
        print(f"GPT VLM: {args.vlm_model} ({args.gpt_client.api})", flush=True)


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _rewrite(args):
    prompt = args.image_prompt
    if prompt is None:
        prompt = genesis_planning.first_frame_prompt(args)
    (args.out / "image_prompt.txt").write_text(prompt.strip() + "\n", encoding="utf-8")


def _image(args):
    path = args.out / "reference.png"
    if args.image:
        with Image.open(args.image) as original:
            rgb = ImageOps.exif_transpose(original).convert("RGB")
        rgb.save(path)
        return
    prompt_path = args.out / "image_prompt.txt"
    if not prompt_path.is_file():
        raise FileNotFoundError(f"Missing {prompt_path}. Start at rewrite or supply --image-prompt.")
    prompt = prompt_path.read_text("utf-8").strip()
    if not prompt:
        raise ValueError(f"Empty first-frame prompt in {prompt_path}")
    from .qwen21_worker import scene_job
    job = scene_job(args, prompt, path)
    write_json(args.out / "image.request.json", job)
    run_worker(args.qwen_python, "qwen21_worker", job, args.devices[0])


def _plan(args):
    write_json(args.out / "plan.json", genesis_planning.understand(args))


def _reconstruct(args):
    repo, config, python = sam3d_backend.installation(
        args.sam3d_repo, args.sam3d_config, args.sam3d_python)
    plan = genesis_planning.parse_plan((args.plan or args.out / "plan.json").read_text("utf-8"), args.mask)
    image = args.out / "reference.png"
    boxes = {o["id"]: o["bbox_2d"] for o in plan["objects"] if o["reconstruct"]}
    device = args.devices[0]
    masks = segmentation.prepare_masks(
        image, boxes, args.out / "masks", masks=args.mask, model=args.sam3_model,
        python=args.sam3_python or segmentation.default_python(device), cuda_visible_devices=device)
    write_json(args.out / "masks" / "index.json", {k: str(v) for k, v in masks.items()})
    job = dict(out=args.out, image=image, masks=masks, config=config, plan=plan, seed=args.seed,
               width=args.width, height=args.width * 9 // 16, fps=args.fps, frames=args.fps * args.seconds,
               background=args.background.expanduser().resolve() if args.background else None)
    run_worker(python, "genesis_reconstruction", job, device, cwd=repo)


def _program(args):
    source = args.program
    if args.start_at == "simulate" and source is None:
        source = args.out / "physics.phys"
    text, program = genesis_planning.author(args, _read(args.out / "scene.json"), source)
    (args.out / "physics.phys").write_text(text.strip() + "\n", encoding="utf-8")
    write_json(args.out / "program.json", program)
    settings = {key: getattr(args, key) for key in
                ("backend", "seed", "substeps", "particle_size", "grid_density")}
    if args.mpm_bounds:
        settings["mpm_bounds"] = [args.mpm_bounds[:3], args.mpm_bounds[3:]]
    return genesis_program.emit_script(args.out, program, settings)


def _simulate(args, script):
    exe = shutil.which(os.path.expanduser(args.genesis_python))
    if not exe:
        raise FileNotFoundError("Missing Genesis Python. Run bash scripts/setup_genesis_gpu.sh "
                                "or set --genesis-python.")
    exe = str(Path(exe).absolute())
    env = worker_environment(exe, args.devices[0] if args.devices else "")
    env["MPLBACKEND"] = "Agg"
    env.pop("TORCH_CUDA_ARCH_LIST", None)
    subprocess.run([exe, "-I", "-u", str(script)], check=True, cwd=ROOT, env=env)


def _render(args):
    scene = _read(args.out / "scene.json")
    if args.camera:
        camera = _read(args.camera)
        scene.update(view=camera["view"], K=camera["K"],
                     background=str((args.camera.parent / camera["background"]).resolve()))
    write_json(args.out / "render.camera.json", {k: scene[k] for k in
               ("view", "K", "background", "width", "height", "frames", "fps")})
    job = dict(out=args.out, scene=scene, program=_read(args.out / "program.json"),
               controls=args.controls, save_gaussians=args.save_gaussians, neighbors=args.neighbors,
               ffmpeg=imageio_ffmpeg.get_ffmpeg_exe())
    run_worker(args.sam3d_python, "genesis_render", job, args.devices[0])
    write_json(args.out / "final.request.json", h3.payload(**_request(args)))


def _request(args):
    return dict(model=args.model, caption=args.prompt, seed=args.seed, seconds=args.seconds,
                steps=args.steps, reference=args.out / "reference.mp4")


def _video(args):
    params = _request(args)
    if not params["reference"].is_file():
        raise FileNotFoundError(params["reference"])
    with server(args, "ref2va") as url:
        generate_video(args, url, args.out / "final.mp4", params)


def run(args):
    args.out = args.out.expanduser().resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    start, end = STAGES.index(args.start_at), STAGES.index(args.stop_after)
    if start > end:
        raise ValueError("--start-at must not come after --stop-after")
    args.devices = [d.strip() for d in args.devices.split(",") if d.strip()]
    if args.tp is None:
        args.tp = 2 if len(args.devices) % 2 == 0 else 1
    settings = args.out / "inference.json"
    previous = _read(settings) if start and settings.exists() else {}
    for name, default in DEFAULTS.items():
        if getattr(args, name) is None:
            setattr(args, name, previous.get(name, default))
    if not args.prompt or not args.prompt.strip():
        raise ValueError("supply --prompt for the first run")
    if args.image and args.stop_after == "rewrite":
        raise ValueError("--image skips rewriting. Remove --image to generate a first-frame prompt.")
    if args.image_prompt is not None and not args.image_prompt.strip():
        raise ValueError("--image-prompt cannot be empty")
    if args.width % 32 or args.repairs < 0:
        raise ValueError("use a width divisible by 32 and a nonnegative --repairs")
    genesis_program.number(args.particle_size, "particle_size", 1e-8)
    if args.mpm_bounds:
        for lo, hi in zip(args.mpm_bounds[:3], args.mpm_bounds[3:]):
            if not lo < hi:
                raise ValueError("--mpm-bounds requires lower < upper for each axis")
    if start > STAGES.index("reconstruct") and (args.out / "scene.json").exists():
        scene = _read(args.out / "scene.json")
        if (scene["frames"], scene["fps"], scene["width"]) != (
                args.fps * args.seconds, args.fps, args.width):
            raise ValueError("resume at reconstruct to change --seconds, --fps or --width")
    # A supplied frame bypasses both VLM rewriting and T2I. An explicit prompt
    # replaces the saved one even when resuming at image.
    if args.image and args.start_at == "rewrite":
        start = STAGES.index("image")
    elif args.image_prompt is not None and args.start_at == "image":
        start = STAGES.index("rewrite")
    selected = STAGES[start:end + 1]
    needs_gpu = (("image" in selected and not args.image)
                 or "reconstruct" in selected or "render" in selected
                 or ("simulate" in selected and args.backend == "gpu")
                 or ("video" in selected and not args.ref2va_url))
    if needs_gpu and not args.devices:
        raise ValueError("the selected stages require at least one GPU ID in --devices")
    _configure_vlm(args, selected)
    write_json(settings, {key: getattr(args, key) for key in DEFAULTS})
    stages = dict(rewrite=_rewrite, image=_image, plan=_plan, reconstruct=_reconstruct,
                  render=_render, video=_video)
    script = None
    for name in selected:
        print(f"[Genesis pipeline] {name} -> {args.out}", flush=True)
        try:
            if name == "program":
                script = _program(args)
            elif name == "simulate":
                # On resume compile the saved .phys, never trust an existing Python file.
                _simulate(args, script or _program(args))
            else:
                stages[name](args)
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"{name} worker failed with exit code {exc.returncode}. "
                               f"After fixing the error, resume with --out {args.out} --start-at {name}") from exc
    outputs = dict(rewrite="image_prompt.txt", image="reference.png", plan="plan.json", reconstruct="scene.json",
                   program="physics.py", simulate="motion", render="reference.mp4", video="final.mp4")
    print(args.out / outputs[args.stop_after])
