"""Run Meta's SAM 3D Objects notebook API once per image in its own environment."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from .geometry import rotation
from .runtime import worker_environment


def _mask(path, size):
    with Image.open(path) as im:
        if im.size != size:
            raise ValueError(f"{path}: mask size {im.size} differs from image size {size}")
        foreground = np.asarray(im.convert("L")) != 0
    if not foreground.any():
        raise ValueError(f"{path}: empty foreground mask")
    return foreground


def installation(repo, config, python):
    """Fail before starting any GPU service when the required files are missing."""
    repo = Path(repo).expanduser().resolve()
    config = (Path(config).expanduser().resolve() if config is not None
              else repo / "checkpoints/hf/pipeline.yaml")
    if not (repo / "notebook/inference.py").is_file():
        raise FileNotFoundError(f"Missing SAM 3D Objects checkout at {repo}/notebook/inference.py")
    if not config.is_file():
        raise FileNotFoundError(f"Missing SAM 3D Objects checkpoint configuration: {config}. "
                                "Set --sam3d-config to the downloaded pipeline.yaml. See docs/sam3d.md")
    executable = shutil.which(os.path.expanduser(python))
    if not executable:
        raise FileNotFoundError(f"Missing SAM 3D Objects Python interpreter: {python}")
    return repo, config, executable


def reconstruct(image: Path, masks: dict[str, Path], out: Path, *, repo: Path,
                config: Path | None = None, python: str = sys.executable,
                seed: int = 42, device: str | None = None) -> dict[str, Path]:
    """Return full-resolution NPZ clouds in camera axes, still in model units.

    Objects keep their local origins. Physical placement and metric scaling belong
    to scene registration. All paths may be relative to the calling process.
    """
    if not masks:
        raise ValueError("SAM 3D Objects requires at least one instance mask")
    repo, config, executable = installation(repo, config, python)

    image = Path(image).resolve(strict=True)
    out = Path(out).resolve()
    with Image.open(image) as im:
        size = im.size
    jobs = {}
    for i, (name, mask) in enumerate(masks.items()):
        path = Path(mask).resolve(strict=True)
        _mask(path, size)  # Catch invalid masks before loading the GPU model.
        # Scene IDs may be arbitrary model-generated text. Keep them out of paths.
        jobs[name] = {"mask": str(path), "asset": f"object_{i:03d}.npz"}
    out.mkdir(parents=True, exist_ok=True)
    paths = {name: out / job["asset"] for name, job in jobs.items()}
    env = worker_environment(executable, device)
    env.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
    env.setdefault("MPLBACKEND", "Agg")
    root = str(Path(__file__).resolve().parents[1])
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (root, env.get("PYTHONPATH"))))
    # Keep the interpreter symlink intact so that virtualenv discovery works.
    command = [str(Path(executable).absolute()), "-m", "code2image.sam3d_backend"]
    # Keep any previous reconstruction intact if a later object fails.
    with TemporaryDirectory(dir=out) as stage:
        request = dict(image=str(image), config=str(config), out=stage, seed=seed, objects=jobs)
        try:
            subprocess.run(command, input=json.dumps(request), text=True, check=True, cwd=repo, env=env)
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"SAM 3D Objects inference failed (exit {exc.returncode}), "
                               "see worker output above") from exc
        for target in (*paths.values(), out / "reconstruction.json"):
            (Path(stage) / target.name).replace(target)
    return paths


def _array(tensor):
    return tensor.detach().float().cpu().numpy()


def _rotations(wxyz):
    q = np.asarray(wxyz, dtype=float).reshape(-1, 4)
    norm = np.linalg.norm(q, axis=1, keepdims=True)
    if not np.isfinite(norm).all() or np.any(norm == 0):
        raise ValueError("Invalid SAM 3D Objects quaternion")
    return rotation((q[:, [1, 2, 3, 0]] / norm).T).transpose(2, 0, 1)


def _export(output, target):
    """Bake the camera orientation into the means and ellipsoids, preserving DC."""
    pose = {key: _array(output[key]).reshape(-1) for key in ("rotation", "translation", "scale")}
    # SceneVisualizer.object_pointcloud uses PyTorch3D row vectors x @ R.
    # Transpose for column vectors and change left/up/forward to right/down/forward.
    camera = np.diag([-1., -1., 1.]) @ _rotations(pose["rotation"])[0].T
    gs = output["gs"]
    means = _array(gs.get_xyz) @ camera.T
    axes = camera @ _rotations(_array(gs.get_rotation))
    scales = _array(gs.get_scaling)
    # The getters include SAM's scale and opacity biases and minimum kernel size.
    # Work in linear units to preserve even fully opaque splats without a logit.
    L = axes * scales[:, None, :]
    covariances = L @ L.transpose(0, 2, 1)
    dc = _array(gs.get_features)[:, 0, :]
    colors = np.clip(0.5 + dc / np.sqrt(4 * np.pi), 0, 1)
    opacities = _array(gs.get_opacity).reshape(-1)
    if not len(means) or np.any(scales <= 0) or not all(
            np.isfinite(a).all() for a in (means, covariances, colors, opacities, *pose.values())):
        raise ValueError(f"{target}: invalid SAM 3D Objects reconstruction")
    np.savez(target, means=means, covariances=covariances, colors=colors, opacities=opacities)
    return {key: value.tolist() for key, value in pose.items()}


def configure_cuda():
    """Use this environment's compiler for SAM 3D and standalone gsplat workers."""
    # Mirror setup_sam3d_gpu.sh for extensions that build on first use (gsplat).
    # Do not inherit the GPU container's list of targets for a newer PyTorch.
    os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
    if arch := os.getenv("SAM3D_CUDA_ARCH_LIST"):
        os.environ["TORCH_CUDA_ARCH_LIST"] = arch
    cuda_include = Path(sys.prefix) / "targets/x86_64-linux/include"
    if (cuda_include / "cuda_runtime.h").is_file():
        os.environ["CUDA_INC_PATH"] = str(cuda_include)
    # notebook/inference.py sets CUDA_HOME from CONDA_PREFIX at import time.
    os.environ["CONDA_PREFIX"] = sys.prefix
    if (Path(sys.prefix) / "bin/nvcc").is_file():
        os.environ["CUDA_HOME"] = sys.prefix


def load_model(config):
    """Load once in a SAM 3D subprocess whose working directory is the checkout."""
    configure_cuda()
    sys.path.insert(0, str(Path.cwd() / "notebook"))
    try:
        from inference import Inference
    except ImportError as exc:
        raise SystemExit(f"Cannot load SAM 3D Objects with {sys.executable}: {exc}. "
                         "Use --sam3d-python or SAM3D_PYTHON for Meta's inference environment. "
                         "See docs/sam3d.md") from exc
    return Inference(str(config), compile=False)


def _worker(request):
    out = Path(request.pop("out"))
    with Image.open(request["image"]) as im:
        size = im.size
        image = np.array(im.convert("RGB"))
    model = load_model(request["config"])
    for name, job in request["objects"].items():
        print(f"Reconstructing {name} with SAM 3D Objects", flush=True)
        mask = _mask(job["mask"], size)
        output = model(image, mask, seed=request["seed"])
        job["pose"] = _export(output, out / job["asset"])
        del output
    request["pose_convention"] = "SAM 3D local to PyTorch3D camera, wxyz, row vectors"
    request["asset_frame"] = "local origin, model units, OpenCV camera axes (+right +down +forward)"
    (out / "reconstruction.json").write_text(
        json.dumps(request, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    _worker(json.load(sys.stdin))
