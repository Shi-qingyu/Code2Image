"""Collect final stage products and check that recorded calls agree with the run."""

import hashlib
from pathlib import Path
import shutil

from ...runtime import write_json
from ...video_edit.cache import read, signature
from .page import write_index


def copy_files(source, dest, *patterns):
    for pattern in patterns:
        for path in sorted(source.glob(pattern)):
            if path.is_symlink() or not path.is_file():
                continue
            target = dest / path.relative_to(source)
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, target)


def assemble(case: Path, root: Path, instruction, status, *, mode="live", failed_stage=""):
    """Also works with partial artifacts. Never depend on the original asset paths."""
    root.mkdir(parents=True, exist_ok=True)
    source = case / "source"
    copy_files(source, root / "01_qwen/output", "grounding.json", "inventory.json")
    copy_files(source, root / "02_sam3/input", "inventory.json", "frames.json")
    copy_files(source, root / "02_sam3/output", "tracks.json", "tracks.mp4", "masks/*/*.png")
    copy_files(source, root / "03_sam3d/input", "scene_plan.json", "frames.json", "tracks.json", "inventory.json")
    registered = root / "03_sam3d/output"
    copy_files(source, registered, "camera.json", "scene_assets.json", "background*.png", "assets/*")
    if (registered / "scene_assets.json").exists():
        # Preserve the original manifest and provide a separate portable asset lookup.
        rows = read(registered / "scene_assets.json")["objects"]
        assets = {o["id"]: dict(keyframe=o.get("keyframe"), files={
            k: "assets/" + Path(o[k]).name for k in ("asset", "mesh", "glb", "ply") if o.get(k)
        }) for o in rows if o.get("asset")}
        write_json(registered / "objects.json", assets)
    copy_files(case, root / "04_gpt/output", "trace.json", "tools.json")
    copy_files(case, root / "05_simulation/input", "model.json")
    copy_files(case, root / "05_simulation/output", "simulation.json", "binding_*.npz",
               "draft.mp4", "comparison.mp4")
    info = dict(instruction=instruction, mode=mode, status=status, failed_stage=failed_stage)
    if failed_stage:
        info["missing"] = [f"任务在 {failed_stage} 阶段失败，后续调用可能尚未发生。"]
    write_json(root / "info.json", info)
    return write_index(root)


def verify_calls(case):
    """Check the model-facing payloads, including unsuccessful GPT requests."""
    root = case / "model_io"
    qwen = root / "01_qwen/calls/0000"
    receipt = read(case / "source/attempts/ground/000.json")
    system = (qwen / "input/system.txt").read_text(encoding="utf-8")
    prompt = (qwen / "input/prompt.json").read_text(encoding="utf-8")
    if (hashlib.sha256((system + prompt).encode()).hexdigest() != receipt["input_sha256"]
            or (qwen / "output/response.txt").read_bytes() != receipt["output"].encode()
            or any(not (qwen / f"input/frame_{i:05d}.png").is_file() for i in receipt["indices"])):
        raise ValueError("Qwen archive does not match the grounding receipt")
    for stage, filename in (("02_sam3", "candidates.json"), ("03_sam3d", "prediction.json")):
        slots = sorted((root / stage / "calls").glob("*"))
        if not slots or any(not (s / "input/image.png").is_file()
                            or not (s / "input/request.json").is_file()
                            or not (s / "output" / filename).is_file() for s in slots):
            raise ValueError(f"Incomplete {stage} archive")
    calls = read(case / "trace.json")["gpt_calls"]
    slots = sorted((root / "04_gpt/calls").glob("*"))
    for slot, call in zip(slots, calls, strict=True):
        if signature(read(slot / "input/prompt.json")) != call["request"]:
            raise ValueError("GPT prompt differs from the recorded request")
        if "response" in call:
            if signature((slot / "output/response.txt").read_bytes().decode()) != call["response"]:
                raise ValueError("GPT text differs from the recorded response")
        elif read(slot / "status.json")["status"] != "error":
            raise ValueError("Missing failed GPT call record")
