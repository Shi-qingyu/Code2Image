"""Turn VLM boxes or supplied masks into object-aligned SAM 3D inputs."""

import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from PIL import Image


DEFAULT_SAM3 = Path("/mnt/geminihzceph/public/model/SegModel/sam3")


def default_python(device):
    """Shared workspaces can have separate CPU and CUDA builds of PyTorch."""
    root = Path(__file__).resolve().parents[1]
    cpu = root / ".venv-sam3/bin/python"
    gpu = root / ".venv-sam3-gpu/bin/python"
    prefer_gpu = device not in (None, "", "-1") and Path("/dev/nvidiactl").exists()
    candidates = (gpu, cpu) if prefer_gpu else (cpu, gpu)
    return next((str(p) for p in candidates if os.access(p, os.X_OK)), sys.executable)


def pixel_box(box, size):
    """Convert Qwen's normalized xyxy coordinates to source image pixels."""
    if (not isinstance(box, (list, tuple)) or len(box) != 4
            or any(type(v) not in (int, float) for v in box)
            or not (0 <= box[0] < box[2] <= 1000 and 0 <= box[1] < box[3] <= 1000)):
        raise ValueError("expected [x1,y1,x2,y2] with positive area in 0..1000")
    width, height = size
    return [v * scale / 1000 for v, scale in zip(box, (width, height, width, height))]


def _binary_mask(path, size, name):
    with Image.open(path) as mask:
        if mask.size != size:
            raise ValueError(f"{name}: mask size {mask.size} differs from image size {size}")
        if mask.has_transparency_data:
            alpha = mask.convert("RGBA").getchannel("A")
            if alpha.getextrema()[0] < 255:
                mask = alpha
        gray = mask.convert("L")
    threshold = 1 if gray.getextrema()[1] <= 1 else 128
    binary = gray.point(lambda v: 255 if v >= threshold else 0)
    if not binary.getbbox():
        raise ValueError(f"{name}: empty foreground mask")
    return binary


def prepare_masks(image: Path, boxes: dict, out: Path, *, masks: dict | None = None,
                  model=DEFAULT_SAM3, python=sys.executable, device="auto",
                  cuda_visible_devices: str | None = None, loaded=None) -> dict[str, Path]:
    """Provide one binary PNG for each requested ID. Manual masks override boxes.

    An ID with a supplied mask may have a null box. Only missing masks require
    torch and transformers, loaded once in a separate process for all boxes.
    """
    masks = masks or {}
    unknown = masks.keys() - boxes.keys()
    if unknown:
        raise ValueError(f"unknown mask IDs: {sorted(unknown)}")
    image = Path(image).resolve(strict=True)
    with Image.open(image) as source:
        size = source.size
    targets = {name: out / f"mask_{i:03}.png" for i, name in enumerate(boxes)}
    inputs = {image, *(Path(path).resolve() for path in masks.values())}
    if any(path.resolve() in inputs for path in targets.values()):
        raise ValueError("choose a different mask output directory to avoid replacing an input")
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)
        pending = {}
        for name, target in targets.items():
            if name in masks:
                _binary_mask(masks[name], size, name).save(stage / target.name)
                continue
            try:
                box = pixel_box(boxes[name], size)
            except ValueError as exc:
                raise ValueError(f"{name}: supply a mask or a valid box ({exc})") from exc
            pending[name] = (box, str(stage / target.name))
        if pending:
            job = dict(image=str(image), items=list(pending.values()), model=str(model), device=device)
            if loaded is not None:
                _segment(**job, loaded=loaded)
            else:
                # This module also runs as a standalone worker in the SAM 3 environment.
                from .runtime import worker_environment
                env = worker_environment(python, cuda_visible_devices)
                try:
                    subprocess.run([str(python), str(Path(__file__).resolve())], env=env,
                                   input=json.dumps(job), text=True, check=True)
                except subprocess.CalledProcessError as exc:
                    raise RuntimeError(f"SAM 3 segmentation failed with exit code {exc.returncode}") from exc
            for name, (_, path) in pending.items():
                _binary_mask(path, size, name).save(path)
        for target in targets.values():
            (stage / target.name).replace(target)
    return targets


def load_tracker(model, device):
    """Use the instance tracker so similar objects get separate masks in box order."""
    import torch
    from transformers import Sam3TrackerModel, Sam3TrackerProcessor

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    details = ""
    if device.startswith("cuda"):
        visible = os.getenv("CUDA_VISIBLE_DEVICES", "all")
        details = f" ({torch.cuda.get_device_name(device)}, CUDA_VISIBLE_DEVICES={visible})"
    print(f"SAM 3: device={device}{details}, torch={torch.__version__}, python={sys.executable}",
          flush=True)
    processor = Sam3TrackerProcessor.from_pretrained(model)
    tracker = Sam3TrackerModel.from_pretrained(model).to(device).eval()
    return processor, tracker, device


def _segment(image, items, model, device, loaded=None):
    import torch

    processor, tracker, device = loaded or load_tracker(model, device)
    boxes, paths = zip(*items)
    with Image.open(image) as source, torch.inference_mode():
        inputs = processor(images=source.convert("RGB"), input_boxes=[list(boxes)],
                           return_tensors="pt").to(device)
        result = tracker(**inputs, multimask_output=False)
        masks = processor.post_process_masks(result.pred_masks.cpu(), inputs["original_sizes"].cpu())[0]
        if tuple(masks.shape) != (len(paths), 1, source.height, source.width):
            raise RuntimeError(f"unexpected SAM 3 output shape {tuple(masks.shape)}")
        for path, mask in zip(paths, masks[:, 0]):
            Image.fromarray(mask.numpy().astype("uint8") * 255).save(path)


if __name__ == "__main__":
    _segment(**json.load(sys.stdin))
