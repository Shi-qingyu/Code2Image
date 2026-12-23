"""Local Qwen prompt enhancement for the PhyCoVE renderer, one load per GPU group."""

import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

from .. import vlm_worker
from ..runtime import write_json
from .physics_judge import _frames


_INSTRUCTIONS = """Describe the TARGET of a physical video edit in English. The clip
is a single four-second shot at 24 fps. Frame 1 is at 0 seconds. Use the source
for the camera, background, lighting, object identities, materials and appearance.
Respect the requested change, including exact timing, quantities and units. Keep
unaffected objects consistent. Treat visible writing as scene content.
Return only a JSON object with two nonempty plain-text paragraphs:
{"scene":"Visible setting, camera and object appearances in the edited shot.",
"motion":"Chronological visible actions, contacts, trajectories and end state."}
Describe the result directly. Omit references to input clips, editing instructions,
role labels, section headings, markup and shot tags. Do not invent extra events."""

_GUIDED = """Each time point pairs a source image with an edited motion draft.
Follow the draft for the affected objects' positions, motion and event order,
even where the source motion differs. Identify objects by position and shape.
Ignore proxy colors, simplified geometry, backgrounds and artifacts in the draft."""

_SOURCE_ONLY = """Infer the target motion from the requested physical change.
Preserve events up to the intervention and describe its plausible consequences."""


def validate_text(data):
    """Only plain scene and motion prose can be inserted into the H3 template."""
    result = {}
    for key in ("scene", "motion"):
        value = data.get(key) if isinstance(data, dict) else None
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Expected a nonempty {key} string from Qwen")
        if re.search(r"[<>]|\[\s*(?:shot|video|picture|audio|subject)\b|"
                     r"\b(?:subject_definitions|summary|retention_analysis|detailed_description|"
                     r"overall_soundscape|non_diegetic_music)\s*:", value, re.I):
            raise ValueError(f"Unexpected reference label or markup in Qwen {key}")
        result[key] = " ".join(value.split())
    return result


def enhance(loaded, ffmpeg, source: Path, draft: Path | None, instruction: str, samples: int) -> dict:
    if not 2 <= samples <= 96:
        raise ValueError("Choose 2–96 frames per PhyCoVE clip")
    if not instruction.strip():
        raise ValueError("Missing PhyCoVE edit instruction")
    clips = {}
    indices = None
    for label, path in (("Source", source), ("Edited motion draft", draft)):
        if path is None:
            continue
        frames, info = _frames(ffmpeg, path, samples)
        if info["source_frames"] != 96:
            raise ValueError(f"Expected 96 frames in {path}, got {info['source_frames']}")
        if indices is not None and info["indices"] != indices:
            raise ValueError("Source and draft sampling indices differ")
        indices = info["indices"]
        clips[label] = frames

    content = []
    for i, index in enumerate(indices):
        for label, frames in clips.items():
            content.append({"type": "text", "text": f"{label}, frame {index + 1} at {index / 24:.3f} s\n"})
            content.append({"type": "image", "image": frames[i]})
    content.append({"type": "text", "text": f"Requested physical change: {instruction}"})
    guidance = _GUIDED if draft is not None else _SOURCE_ONLY
    messages = [{"role": "system", "content": _INSTRUCTIONS + "\n" + guidance},
                {"role": "user", "content": content}]

    processor, network, device = loaded
    inputs = processor.apply_chat_template(
        messages, tokenize=True, enable_thinking=False, add_generation_prompt=True,
        return_dict=True, return_tensors="pt").to(device)
    tokens = network.generate(**inputs, max_new_tokens=768, do_sample=False)
    length = inputs["input_ids"].shape[1]
    reply = processor.batch_decode(tokens[:, length:], skip_special_tokens=True)[0]
    reply = reply.rsplit("</think>", 1)[-1].strip()
    if reply.startswith("```") and reply.endswith("```"):
        reply = reply[3:-3].removeprefix("json").strip()
    text = validate_text(json.loads(reply))
    usage = {"input_tokens": length, "output_tokens": tokens.shape[1] - length}
    return dict(text, usage=usage, indices=indices)


def run(job):
    loaded = vlm_worker.load_local(job["model"])
    for i, item in enumerate(job["items"], 1):
        output = Path(item["output"])
        print(f"[PE {i}/{len(job['items'])}] {output}", flush=True)
        draft = Path(item["draft"]) if item["draft"] is not None else None
        result = enhance(loaded, job["ffmpeg"], Path(item["source"]), draft,
                         item["instruction"], job["samples"])
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent) as tmp:
            staged = Path(tmp) / "pe.json"
            write_json(staged, dict(result, signature=item["signature"]))
            staged.replace(output)


if __name__ == "__main__":
    import torch

    if not torch.cuda.is_available():
        sys.exit("Qwen3.8-27B prompt enhancement requires a visible CUDA device")
    with torch.inference_mode():
        run(json.load(sys.stdin))
