"""Single-shot image → rigid Gaussian draft → Ref2VA, with resumable artifacts."""

import os
from pathlib import Path
import shutil
import subprocess

import imageio_ffmpeg

from . import baseline, coding, reconstruction, sam3d_backend, segmentation
from .bench import h3
from .bench.inference import generate_video, server
from .pipeline import write_json


ROOT = Path(__file__).resolve().parents[1]


def _prepare(args, assets):
    if not any((args.image, args.prompt, args.scene, args.draft)):
        args.image = ROOT / "inputs/ball.jpg"
        args.prompt = "篮球落在桌面上，反弹后向右滚动"
    if not args.image:
        raise ValueError("full requires --image with --prompt, --scene or --draft")
    if args.prompt is not None and not args.prompt.strip():
        raise ValueError("--prompt cannot be empty")
    if len(args.draft or args.scene or []) > 1:
        raise ValueError("full accepts a single --scene or --draft")
    if args.draft and (args.sam3d or args.masks_only):
        raise ValueError("--draft skips segmentation and reconstruction")
    if args.samples < 32:
        raise ValueError("--samples must be at least 32")
    args.sam3d = not args.draft
    baseline.prepare_options(args, assets)


def _check(args, assets):
    """Inspect selected local dependencies without loading models or contacting APIs."""
    problems = []

    def check_python(label, python, modules, hint):
        print(f"{label} Python: {python}")
        probe = ("import importlib.util as u, sys; "
                 "print(', '.join(m for m in sys.argv[1:] if u.find_spec(m) is None))")
        try:
            result = subprocess.run([python, "-c", probe, *modules], text=True,
                                    capture_output=True, timeout=30)
        except (OSError, subprocess.TimeoutExpired) as exc:
            problems.append(f"{label}: {exc}. {hint}")
            return
        if result.returncode:
            problems.append(f"{label}: cannot run {python}. {hint}")
        elif result.stdout.strip():
            problems.append(f"{label}: missing {result.stdout.strip()}. {hint}")

    def check_model(label, model, files, *, weights=(".",)):
        print(f"{label} model: {model}")
        folder = Path(model)
        if folder.is_absolute() or folder.is_dir() or model.startswith("."):
            for pattern in files:
                path = folder / pattern
                if not path.is_file() or not path.stat().st_size:
                    problems.append(f"{label}: missing {path}")
            for subdir in weights:
                if not baseline.has_weights(folder / subdir):
                    problems.append(f"{label}: missing or incomplete weights in {folder / subdir}")

    def check_server(label, binary, option):
        executable = shutil.which(binary)
        if not executable:
            problems.append(f"{label}: missing {binary}. Run bash scripts/setup_sglang_gpu.sh "
                            f"or specify {option}")
        else:
            print(f"{label} SGLang: {executable}")
            if label == "H3":
                path = str(Path(executable).parent) + os.pathsep + os.getenv("PATH", "")
                for tool in ("ffmpeg", "ffprobe"):
                    if not shutil.which(tool, path=path):
                        problems.append(f"H3: missing {tool} on PATH")

    print(f"Image: {args.image}")
    if args.draft or args.scene:
        name, data, reference = next(baseline.inputs(args))
        caption = args.prompt or data.get("prompt")
        if not args.masks_only and (not isinstance(caption, str) or not caption.strip()):
            problems.append(f"{name} needs --prompt or a stored prompt")
        if reference:
            print(f"Draft: {reference} {_draft_info(reference)}")
            need_sam3 = need_sam3d = False
        else:
            scene, _, _, pending = reconstruction.instance_inputs(
                args, dict(data, fps=24, frames=args.frames), args.out, assets)
            if args.program:
                coding.load_program(args.program, scene)
            need_sam3 = bool(pending.keys() - args.mask.keys())
            need_sam3d = bool(pending)
    else:
        # The VLM has not determined object IDs yet.
        need_sam3 = not (args.mask or args.sam3d_cloud)
        need_sam3d = not args.sam3d_cloud
    planning = not (args.draft or args.scene)
    if planning and coding.plans_scene(args):
        print("Planner: GPT")
    elif planning or (args.coding_agent == "vlm" and not args.masks_only):
        model, tp = baseline.planner_settings(args)
        if args.planner_url:
            print(f"Planner: external service, model {model}")
        elif coding.local_transformers(args):
            check_model("VLM", model, ["config.json"])
            check_python("VLM", args.vlm_python, ["torch", "transformers", "PIL"],
                         "Set --vlm-python to the Transformers environment")
        else:
            print(f"Planner TP: {tp}")
            check_model("Planner", model, ["config.json"])
            check_server("Planner", args.planner_sglang or args.sglang, "--planner-url")
    for path in (*args.mask.values(), *args.sam3d_cloud.values(), *assets.values()):
        if not path.is_file():
            problems.append(f"Missing input: {path}")

    if need_sam3:
        device = args.devices[0] if args.devices else None
        check_model("SAM 3", args.sam3_model, ["config.json"])
        check_python("SAM 3", args.sam3_python or segmentation.default_python(device),
                     ["torch", "transformers", "PIL"], "Set SAM3_PYTHON. See docs/sam3d.md")
    if need_sam3d and not args.masks_only:
        try:
            _, config, python = sam3d_backend.installation(
                args.sam3d_repo, args.sam3d_config, args.sam3d_python)
            print(f"SAM 3D configuration: {config}")
            check_python("SAM 3D", python,
                         ["torch", "omegaconf", "hydra", "pytorch3d", "kaolin", "moge", "spconv"],
                         "Run bash scripts/setup_sam3d_gpu.sh or set SAM3D_PYTHON")
        except OSError as exc:
            problems.append(str(exc))
    if not (args.masks_only or args.draft_only):
        if args.ref2va_url:
            print("H3: external Ref2VA service")
        else:
            check_model("H3", args.model, ["Ref2VA/model_index.json"],
                        weights=("Ref2VA/transformer", "Ref2VA/text_encoder"))
            check_server("H3", args.sglang, "--ref2va-url")
    if problems:
        raise RuntimeError("Dependency check failed:\n  - " + "\n  - ".join(problems))
    print("Local files and dependencies OK. GPU execution and external services were not tested.")


def _video_info(path):
    try:
        frames, seconds = imageio_ffmpeg.count_frames_and_secs(path)
    except (RuntimeError, ValueError) as exc:
        raise RuntimeError(f"Cannot decode video {path}") from exc
    if frames < 2 or seconds <= 0:
        raise RuntimeError(f"Empty or invalid video {path}")
    return {"frames": frames, "seconds": seconds}


def _draft_info(path):
    info = _video_info(path)
    if not 2 <= info["seconds"] <= 15:
        raise ValueError(f"H3 needs a 2–15 second reference video, got {info['seconds']}s: {path}")
    return info


def run_full(args, assets):
    _prepare(args, assets)
    if args.check:
        return _check(args, assets)

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    state = {"image": str(args.image), "seconds": args.seconds, "devices": args.devices}
    if args.coding_agent == "vlm" and not args.masks_only:
        state["coding_model"] = baseline.planner_settings(args)[0]
    if args.gpt_client:
        state.update(coding_model=args.gpt_client.model, reasoning_effort=args.gpt_client.effort)

    def update(stage, status="running", **fields):
        state.update(stage=stage, status=status, **fields)
        tmp = out / "inference.part.json"
        write_json(tmp, state)
        tmp.replace(out / "inference.json")
        print(f"[{stage}] {status}", flush=True)

    update("input" if args.draft or args.scene else "planning")
    try:
        name, data, reference = next(baseline.inputs(args))
        if reference:
            state["draft_info"] = _draft_info(reference)
        else:
            state["plan"] = str(args.scene[0].resolve() if args.scene else out / "planned.json")
        params = baseline.prepare_job(args, name, data, reference, out, assets, progress=update)
        if params is None:
            update("segmentation", "masks_ready", masks=str(out / "masks/index.json"))
            return
        if not reference:
            state["draft_info"] = _draft_info(params["reference"])
            if args.coding_agent or args.program:
                state.update(program=str(out / "program.py"), events=str(out / "program.events.json"),
                             dynamic_gaussians=str(out / "dynamic_gaussians.npz"))
        target = out / "final.mp4"
        request = target.with_suffix(".request.json")
        write_json(request, h3.payload(**params))
        state.update(draft=str(params["reference"]), request=str(request), seed=params["seed"],
                     prompt=params["caption"], model=args.model)
        print(f"Draft ready: {params['reference']}", flush=True)
        if args.draft_only:
            update("draft", "draft_ready")
            return
        update("ref2va")
        with server(args, "ref2va") as url:
            info = generate_video(args, url, target, params, verify=_video_info)
        update("ref2va", "completed", final_video=str(target), final_info=info)
        print(f"Saved {target}", flush=True)
    except (Exception, KeyboardInterrupt) as exc:
        update(state["stage"], "failed", error_type=type(exc).__name__)
        raise
