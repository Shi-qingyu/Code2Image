"""Export partial inspection pages for pre-recording batch runs. No inference."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil

from PIL import Image

from ...runtime import write_json
from ...video_edit.cache import read
from ..perception import GROUND
from .archive import assemble, copy_files
from .capture import save_boxes, save_images, save_text
from .history import recover_gpt
from .page import write_batch_index


def _old_grounding(source, root, instruction):
    receipt = source / "attempts/ground/000.json"
    if not receipt.is_file():
        return
    raw = read(receipt)
    slot = root / "01_qwen/calls/0000"
    (slot / "input").mkdir(parents=True)
    (slot / "output").mkdir()
    missing = []
    indices = raw["indices"]
    prompt = json.dumps(dict(instruction=instruction, allowed_indices=indices), ensure_ascii=False)
    if hashlib.sha256((GROUND + prompt).encode()).hexdigest() == raw.get("input_sha256"):
        save_text(slot, GROUND, prompt)
    else:
        missing.append("原始提示词与当前版本无法核对。")
    content = []
    for i in indices:
        frame = source / f"frames/{i:05d}.png"
        if not frame.is_file():
            missing.append("未保存完整源帧，无法恢复原图输入。")
            break
        with Image.open(frame) as image:
            rgb = image.convert("RGB")
        rgb.thumbnail((640, 360), Image.Resampling.LANCZOS)
        content.extend([dict(type="text", text=f"Source i={i}, t={i / 24:.3f} s\n"),
                        dict(type="image", image=rgb)])
    else:
        content.append(dict(type="text", text=prompt))
        save_images(slot, content, indices)
    (slot / "output/response.txt").write_text(raw["output"], encoding="utf-8")
    shutil.copyfile(receipt, slot / "output/receipt.json")
    if (source / "grounding.json").exists():
        save_boxes(slot, read(source / "grounding.json"))
    write_json(slot / "status.json", dict(status="partial", missing=missing,
               provenance="原始回复取自回执。可用的输入图像按旧版缩放规则从存留源帧重建。"))


def export(run: Path, out: Path):
    run, out = run.resolve(), out.resolve()
    cfg = read(run / "protocol.json")
    if out.is_relative_to(run) or cfg.get("save_model_io"):
        raise ValueError("Use a separate destination and an older run without live recording")
    out.mkdir(parents=True, exist_ok=False)
    edits = {item["id"]: item["instruction"] for item in cfg["inputs"]}
    for case in sorted((run / "cases").glob("*/*/*")):
        key = case.relative_to(run / "cases").as_posix()
        if key not in edits or not case.is_dir() or not case.resolve().is_relative_to(run):
            continue
        root = out / "cases" / key / "model_io"
        source = case / "source"
        result = run / "records" / key / "result.json"
        row = read(result)["row"] if result.exists() else dict(status="interrupted")
        _old_grounding(source, root, edits[key])
        recover_gpt(case, root, edits[key])
        copy_files(source, root / "02_sam3/input", "frames/*.png")
        for name, note in (("02_sam3", "原始逐次框、候选掩码与分数未记录。仅提供留存的源帧和跟踪结果。"),
                           ("03_sam3d", "原始点图和配准前的参数未记录。仅提供留存的配准结果。")):
            stage = root / name
            stage.mkdir(parents=True, exist_ok=True)
            write_json(stage / "evidence.json", dict(status="partial", missing=[note]))
        assemble(case, root, edits[key], row["status"], mode="历史记录（部分恢复）",
                 failed_stage=row.get("failed_stage", ""))
    return write_batch_index(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(export(args.run, args.out))
