"""Batch Qwen-Image-2.1 text-to-image, object reconstruction and viewpoint comparison.

    bash scripts/run_qwen_sam3d.sh --setup --device 0   # first run on a GPU node
    bash scripts/run_qwen_sam3d.sh --device 0
    bash scripts/run_qwen_sam3d.sh --prompt 'a brass alarm clock' --prompt 'a denim backpack'
    bash scripts/run_qwen_sam3d.sh --reuse-images --azimuths 0 30 60 90 180 --elevation 15

Set SAM3D_PYTHON and QWEN_IMAGE_PYTHON to reuse existing interpreters.
Only the opaque-image fallback needs the project's SAM 3 segmentation environment.
"""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from PIL import Image

from . import sam3d_backend, segmentation
from .runtime import run_worker as _worker, worker_environment
from .sam3d_gallery import make_gallery


ROOT = Path(__file__).resolve().parents[1]
QWEN = "/mnt/geminihzceph/public/model/Qwen-Image-2.1"
BACKGROUND = (243, 245, 247)
SUBJECTS = (
    "A vintage burnt-orange instant camera, brushed aluminum trim, black ribbed lens barrel, "
    "a small turquoise shutter button and a cream flash housing",
    "A glossy cobalt-blue stoneware teapot, a curved spout pointing left, an open loop "
    "handle on the right, an ivory lid and a delicate painted white leaf pattern",
    "A miniature mustard-yellow camper van with a white roof, turquoise surfboard on a "
    "roof rack, round headlights, black tires and a spare wheel on the rear door",
)


def _prompt(subject):
    return (
        f"This is an RGBA image with transparency. {subject}. "
        "Photorealistic studio product photograph of one isolated object in three-quarter "
        "view from slightly above. Center the complete object with a clear margin on every "
        "side. Soft diffuse light, crisp contours, detailed materials. No ground plane, "
        "cast shadow, text, logos, people or props. "
        "The image has alpha channel and the background is transparent."
    )


def _interpreter(label, override, prefix, modules, setup, args):
    """Prefer an explicit interpreter, then the project env, then an active GPU env."""
    if override:
        executable = shutil.which(os.path.expanduser(override))
        if not executable:
            raise SystemExit(f"{label}: specified Python not found: {override}. "
                             "Correct the override or unset it and use --setup.")
        return str(Path(executable).absolute())

    target = prefix / "bin/python"
    # The launcher runs in the lightweight renderer venv. An activated Conda
    # environment can still provide the model interpreter through PATH.
    candidates = [str(target)]
    if not (label == "SAM 3D" and os.getenv("SAM3D_ENV")):
        candidates.extend(["python3", "python", sys.executable])
    probe = ("import importlib.util as u, sys; "
             "sys.exit(not all(u.find_spec(m) is not None for m in sys.argv[1:]))")
    seen = set()
    for candidate in candidates:
        executable = shutil.which(candidate)
        if not executable or executable in seen:
            continue
        seen.add(executable)
        env = worker_environment(executable, args.device)
        env["PYTHONPATH"] = str(ROOT)
        result = subprocess.run([executable, "-c", probe, *modules], env=env,
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if result.returncode == 0:
            return str(Path(executable).absolute())

    if not args.setup:
        variable = "SAM3D_PYTHON" if label == "SAM 3D" else "QWEN_IMAGE_PYTHON"
        raise SystemExit(
            f"{label}: no compatible environment found (expected {target}).\n"
            f"Set {variable} to the model's Python, or run on the GPU node:\n"
            f"  bash scripts/run_qwen_sam3d.sh --setup --device {args.device}"
        )

    print(f"Preparing {label} in {prefix}", flush=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.device)
    if label == "SAM 3D":
        env.update(SAM3D_ENV=str(prefix), SAM3D_REPO=str(Path(args.sam3d_repo).expanduser().resolve()))
        if args.sam3d_config:
            env["SAM3D_CONFIG"] = str(Path(args.sam3d_config).expanduser().resolve())
    result = subprocess.run(["bash", str(ROOT / "scripts" / setup)], cwd=ROOT, env=env)
    if result.returncode:
        raise SystemExit(f"{label} setup failed. See the error from {setup} above.")
    return str(target)


def _generate(args):
    manifest = args.out / "samples.json"
    if args.reuse_images:
        return json.loads(manifest.read_text(encoding="utf-8"))["samples"]

    samples, jobs = [], []
    for index, subject in enumerate(args.prompt or SUBJECTS):
        folder = args.out / f"{index:03d}"
        folder.mkdir(parents=True, exist_ok=True)
        seed = args.seed + index
        prompt = _prompt(subject)
        samples.append(dict(subject=subject, seed=seed, prompt=prompt))
        jobs.append(dict(seed=seed, prompt=prompt, path=str(folder / "qwen.png")))

    _worker(args.qwen_python, "qwen21_worker",
            dict(model=args.qwen_model, size=args.size, steps=args.steps,
                 cpu_offload=args.cpu_offload, items=jobs), args.device)
    metadata = dict(model=args.qwen_model, size=args.size, steps=args.steps, samples=samples)
    manifest.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return samples


def _prepare_input(folder, device):
    # Keep the native RGBA. White/black hidden RGB in fully transparent pixels
    # would otherwise become spurious scene context for DINO and MoGe.
    with Image.open(folder / "qwen.png") as source:
        rgba = source.convert("RGBA")
    alpha = rgba.getchannel("A")
    mask = alpha.point(lambda v: 255 if v >= 128 else 0)
    rgb = Image.new("RGB", rgba.size, BACKGROUND)
    rgb.paste(rgba.convert("RGB"), mask=alpha)
    rgb.save(folder / "input.png")
    coverage = mask.histogram()[255] / (mask.width * mask.height)
    if 0.005 < coverage < 0.96:
        mask.save(folder / "mask.png")
        return "alpha"

    # Qwen may return an opaque product shot. The prompt centers a single subject.
    print(f"{folder.name}: using SAM 3 for the foreground", flush=True)
    path = segmentation.prepare_masks(
        folder / "input.png", {"object": [65, 65, 935, 935]}, folder / "sam3",
        model=os.getenv("SAM3_MODEL", str(segmentation.DEFAULT_SAM3)),
        python=os.getenv("SAM3_PYTHON") or segmentation.default_python(device),
        cuda_visible_devices=device,
    )["object"]
    shutil.copyfile(path, folder / "mask.png")
    return "SAM 3"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("outputs/qwen_sam3d"))
    parser.add_argument("--device", default=os.getenv("CUDA_VISIBLE_DEVICES", "0").split(",")[0])
    parser.add_argument("--setup", action="store_true",
                        help="install missing model environments on this GPU node before inference")
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument("--prompt", action="append", help="one subject per image, repeatable")
    sources.add_argument("--reuse-images", action="store_true", help="reuse samples.json and qwen.png files")
    parser.add_argument("--qwen-model", default=os.getenv("QWEN_IMAGE_MODEL", QWEN))
    parser.add_argument("--qwen-python", default=os.getenv("QWEN_IMAGE_PYTHON"))
    parser.add_argument("--size", type=int, default=2048, help="square Qwen image size")
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu-offload", action="store_true", help="offload the Qwen pipeline")
    parser.add_argument("--sam3d-python", default=os.getenv("SAM3D_PYTHON"))
    parser.add_argument("--sam3d-repo", default=os.getenv("SAM3D_REPO", ROOT / "third_party/sam-3d-objects"))
    parser.add_argument("--sam3d-config", default=os.getenv("SAM3D_CONFIG"))
    parser.add_argument("--render-size", type=int, default=768)
    parser.add_argument("--azimuths", type=float, nargs="+", default=list(range(0, 360, 45)))
    parser.add_argument("--elevation", type=float, default=0.0, help="degrees above the input orientation")
    args = parser.parse_args()
    args.out = args.out.expanduser().resolve()
    sam_prefix = Path(os.getenv("SAM3D_ENV") or ROOT / ".venv-sam3d").expanduser().resolve()
    args.sam3d_python = _interpreter(
        "SAM 3D", args.sam3d_python, sam_prefix,
        ("torch", "pytorch3d", "kaolin", "gsplat", "moge", "spconv", "hydra"),
        "setup_sam3d_gpu.sh", args)
    repo, config, python = sam3d_backend.installation(
        args.sam3d_repo, args.sam3d_config, args.sam3d_python)
    print(f"SAM 3D Python: {python}", flush=True)
    if not args.reuse_images:
        args.qwen_python = _interpreter(
            "Qwen-Image-2.1", args.qwen_python, ROOT / ".venv-qwen-image",
            ("torch", "transformers", "accelerate", "diffusers.pipelines.qwenimage21"),
            "setup_qwen_image_gpu.sh", args)
        print(f"Qwen-Image-2.1 Python: {args.qwen_python}", flush=True)

    # Each heavyweight model exits before the next one allocates GPU memory.
    samples = _generate(args)
    items = []
    for index, sample in enumerate(samples):
        folder = args.out / f"{index:03d}"
        sample["mask_source"] = _prepare_input(folder, args.device)
        items.append(dict(folder=str(folder), seed=sample["seed"]))
    angles = [(az, args.elevation) for az in args.azimuths]
    _worker(python, "sam3d_views",
            dict(config=str(config), items=items, angles=angles,
                 size=args.render_size, background=BACKGROUND), args.device, cwd=repo)
    make_gallery(args.out, samples)
    print(f"Gallery: {args.out / 'index.html'}\nOverview: {args.out / 'overview.png'}")


if __name__ == "__main__":
    main()
