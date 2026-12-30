"""Capture model-facing text and images before parsing or tool dispatch."""

import json
import shutil
from contextlib import contextmanager
from pathlib import Path

from PIL import ImageDraw

from ...runtime import write_json


@contextmanager
def recording(root, stage, index, **meta):
    """A terminated call leaves a started receipt and its already persisted inputs."""
    slot = Path(root) / stage / "calls" / f"{index:04d}"
    (slot / "input").mkdir(parents=True)
    (slot / "output").mkdir()
    status = slot / "status.json"
    write_json(status, dict(meta, status="started"))
    try:
        yield slot
    except BaseException as exc:
        # Do not serialize exception strings, transport headers or the process environment.
        write_json(status, dict(meta, status="error", error_type=type(exc).__name__))
        raise
    else:
        write_json(status, dict(meta, status="ok"))


def save_text(slot, system, prompt):
    (slot / "input/system.txt").write_text(system, encoding="utf-8")
    (slot / "input/prompt.json").write_text(prompt, encoding="utf-8")


def save_images(slot, content, indices):
    """Persist the exact RGB thumbnails and interleaved frame labels consumed by Qwen."""
    remaining = iter(indices)
    messages = []
    for entry in content:
        if entry["type"] == "text":
            messages.append(dict(type="text", text=entry["text"]))
        else:
            index = next(remaining)
            name = f"frame_{index:05d}.png"
            image = entry["image"]
            image.save(slot / "input" / name)
            messages.append(dict(type="image", frame_index=index, file=name, size=list(image.size)))
    if list(remaining):
        raise ValueError("Grounding image count does not match selected frames")
    write_json(slot / "input/content.json", messages)


class RecordingProcessor:
    """Observe the multimodal boundary without changing shared video_edit workers."""

    def __init__(self, processor, slot, indices):
        self.processor, self.slot, self.indices = processor, slot, indices

    def apply_chat_template(self, messages, **options):
        save_images(self.slot, messages[-1]["content"], self.indices)
        return self.processor.apply_chat_template(messages, **options)

    def batch_decode(self, *args, **kwargs):
        return self.processor.batch_decode(*args, **kwargs)


def save_boxes(slot, inventory):
    """Separate previews leave original model inputs untouched."""
    from PIL import Image

    boxes = {}
    for obj in inventory["objects"]:
        for obs in [dict(frame_index=obj["keyframe"], bbox_2d=obj["bbox_2d"]), *obj.get("observations", [])]:
            boxes.setdefault(obs["frame_index"], []).append((obj["id"], obs["bbox_2d"]))
    for index, rows in boxes.items():
        path = slot / "input" / f"frame_{index:05d}.png"
        if not path.exists():
            continue  # Older runs may no longer have the source frames.
        with Image.open(path) as frame:
            preview = frame.convert("RGB")
        draw = ImageDraw.Draw(preview)
        for name, (l, t, r, b) in rows:
            w, h = preview.size
            x, y = min(w-1, l*w/1000), min(h-1, t*h/1000)
            draw.rectangle((x, y, min(w-1, r*w/1000), min(h-1, b*h/1000)), outline="#43ffcf", width=2)
            draw.text((x, max(0, y-15)), name, fill="white", stroke_fill="black", stroke_width=2)
        preview.save(slot / "output" / f"boxes_{index:05d}.png")


def complete(client, system, prompt, image, root, index, round_index):
    with recording(root, "04_gpt", index, round=round_index) as slot:
        save_text(slot, system, prompt)
        settings = {key: getattr(client, key, None) for key in ("api", "model", "effort")}
        if image is not None:
            name = "image" + image.suffix
            shutil.copyfile(image, slot / "input" / name)
            settings["image"] = name
        write_json(slot / "input/request.json", settings)
        text, info = client.complete(system, prompt, image=image)
        (slot / "output/response.txt").write_text(text, encoding="utf-8")
        write_json(slot / "output/metadata.json", {k: info.get(k) for k in ("model", "api", "effort", "usage")})
        try:
            parsed = json.loads(text.removeprefix("```json").removesuffix("```").strip())
            formatted = json.dumps(parsed, ensure_ascii=False, indent=2, allow_nan=False)
        except (ValueError, RecursionError):
            pass  # Still keep the original text when parsing or validation fails.
        else:
            (slot / "output/response.json").write_text(formatted + "\n", encoding="utf-8")
        return text, info
