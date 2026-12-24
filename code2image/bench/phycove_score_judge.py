"""PhyCoVE full-frame edit adherence and physical commonsense judges.

Read the released rubrics and JSON schema from PhyCoVE/eval/judge without
importing its OpenCV or OpenAI dependencies. Both backends see the same JPEG
sheets. Timestamps come from the aligned 96-frame, 24 fps input timeline.
The local Qwen judge is a proxy for the released Responses API judge.
"""

import ast
import base64
from http.client import HTTPException
from io import BytesIO
import json
import os
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

import numpy as np
from PIL import Image, ImageDraw

from .. import gpt, vlm_worker


def _protocol(repo):
    """Read only literal data and string concatenation from the official scripts."""
    folder = Path(repo) / "eval" / "judge"
    ea = ast.parse((folder / "evaluate.py").read_text(encoding="utf-8"))
    pc = ast.parse((folder / "full_frame_pc.py").read_text(encoding="utf-8"))

    def assignment(tree, name, *, append=False):
        for node in ast.walk(tree):
            if append and isinstance(node, ast.AugAssign) and isinstance(node.op, ast.Add):
                target = node.target
            elif not append and isinstance(node, ast.Assign) and len(node.targets) == 1:
                target = node.targets[0]
            else:
                continue
            if isinstance(target, ast.Name) and target.id == name:
                return node.value
        raise ValueError(f"Missing PhyCoVE judge prompt field {name!r} in {folder}")

    literals = {name: ast.literal_eval(assignment(ea, name))
                for name in ("COMMON", "PC", "EA", "SCHEMA", "timing")}

    def concatenate(node):
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            return concatenate(node.left) + concatenate(node.right)
        if isinstance(node, ast.Name):
            return literals[node.id]
        return ast.literal_eval(node)

    literals["PROMPT"] = concatenate(assignment(pc, "PROMPT"))
    literals["after_onset"] = ast.literal_eval(assignment(pc, "prompt", append=True))
    return literals


def _sheets(frames, label, start=0):
    """Match full_ea_sheets and full_frame_pc.evaluate_video, including PC overlap."""
    if (not isinstance(frames, np.ndarray) or frames.dtype != np.uint8
            or frames.shape != (96, 360, 640, 3)):
        raise ValueError(f"Expected 96 aligned 640x360 uint8 RGB frames for {label}")
    pc = label == "PC"
    cols, width, height = (3, 480, 270) if pc else (4, 320, 180)
    while start < len(frames):
        stop = min(start + cols * cols, len(frames))
        board = Image.new("RGB", (cols * width, cols * (height + 24)), "#202020")
        draw = ImageDraw.Draw(board)
        for slot, i in enumerate(range(start, stop)):
            x, y = slot % cols * width, slot // cols * (height + 24)
            tile = Image.fromarray(frames[i])
            tile.thumbnail((width, height))
            board.paste(tile, (x, y))
            text = (f"Frame {i + 1:03} / 96    {i / 24:.3f}s" if pc else
                    f"{label}  #{i + 1}/96  {i / 24:.3f}s")
            draw.text((x + (6 if pc else 4), y + height + 2), text, fill="white")
        buffer = BytesIO()
        board.save(buffer, format="JPEG", quality=94)
        yield buffer.getvalue()
        if stop == len(frames):
            break
        start = stop - 1 if pc else stop


def _qwen(loaded, sheets, prompt):
    import torch

    processor, network, device = loaded
    # The largest prompt has 18 EA sheets (~19k visual tokens at 32 px/token).
    # Keep the original sheet dimensions and send a single independent turn.
    content = []
    for jpeg in sheets:
        with Image.open(BytesIO(jpeg)) as sheet:
            content.append({"type": "image", "image": sheet.convert("RGB")})
    content.append({"type": "text", "text": prompt})
    inputs = processor.apply_chat_template(
        [{"role": "user", "content": content}], tokenize=True, add_generation_prompt=True,
        enable_thinking=False, return_dict=True, return_tensors="pt").to(device)
    with torch.inference_mode():
        tokens = network.generate(**inputs, max_new_tokens=768, do_sample=False)
    length = inputs["input_ids"].shape[1]
    text = processor.batch_decode(tokens[:, length:], skip_special_tokens=True)[0]
    text = text.rsplit("</think>", 1)[-1].strip()
    if text.startswith("```") and text.endswith("```"):
        text = text[3:-3].removeprefix("json").strip()
    return text, {"input_tokens": length, "output_tokens": tokens.shape[1] - length}


def _openai(model, effort, sheets, prompt, schema):
    content = [{"type": "input_image",
                "image_url": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")}
               for jpeg in sheets]
    content.append({"type": "input_text", "text": prompt})
    payload = dict(model=model, reasoning={"effort": effort}, store=False,
                   input=[{"role": "user", "content": content}],
                   text={"format": {"type": "json_schema", "name": "phycove_judge_score",
                                    "strict": True, "schema": schema}})
    request = Request(gpt._base_url(None) + "/responses", data=json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json"})
    request.add_unredirected_header("Authorization", f"Bearer {gpt._api_key()}")
    proxy = ProxyHandler({}) if request.type == "http" else ProxyHandler()
    try:
        with build_opener(gpt._NoRedirect, proxy).open(
                request, timeout=900 if effort == "max" else 420) as response:
            reply = json.load(response)
        return gpt._output_text(reply, "responses"), reply.get("usage") or {}
    except HTTPError as exc:
        exc.close()
        raise RuntimeError(f"PhyCoVE judge request failed (HTTP {exc.code})") from None
    except (OSError, HTTPException) as exc:
        raise RuntimeError(f"PhyCoVE judge request failed ({type(exc).__name__})") from None
    except (ValueError, AttributeError, KeyError, TypeError, IndexError):
        raise RuntimeError("Malformed PhyCoVE judge response") from None


def _answer(text):
    try:
        answer = json.loads(text)
    except (TypeError, ValueError):
        raise ValueError("PhyCoVE judge did not return JSON") from None
    if (not isinstance(answer, dict) or set(answer) != {"score", "evidence", "limitation"}
            or type(answer["score"]) is not int or not 1 <= answer["score"] <= 5
            or not isinstance(answer["evidence"], str)
            or not isinstance(answer["limitation"], str)):
        raise ValueError("Invalid PhyCoVE judge score or explanation")
    return answer


class Judge:
    """Reuse a single local model per worker, or explicitly select the remote API."""

    def __init__(self, backend, model, effort, repo):
        if backend not in ("qwen", "openai"):
            raise ValueError("Expected a qwen or openai judge")
        self.backend = backend
        self.model = str(model)
        self.effort = effort if backend == "openai" else None
        self.protocol = _protocol(repo)
        self.loaded = None
        if backend == "qwen":
            # Fail once at startup if a worker lacks its GPUs or model weights.
            import torch
            visible = os.getenv("CUDA_VISIBLE_DEVICES", "")
            if not visible or torch.cuda.device_count() != len(visible.split(",")):
                raise RuntimeError(f"Cannot use all requested GPUs ({visible}). Check --devices")
            self.loaded = vlm_worker.load_local(self.model)

    def score(self, axis, source, target, candidate, instruction, onset):
        """The onset is an inclusive, zero-based index on the 24 fps timeline."""
        if isinstance(onset, bool) or not isinstance(onset, (int, np.integer)) or not 0 <= onset < 96:
            raise ValueError("Expected a zero-based onset in [0, 95]")
        onset = int(onset)
        protocol = self.protocol
        if axis == "pc":
            sheets = list(_sheets(candidate, "PC", onset))
            prompt = protocol["PROMPT"] + (protocol["after_onset"] if onset else "")
            counts = {"candidate": 96 - onset}
        elif axis == "ea":
            if not isinstance(instruction, str) or not instruction.strip():
                raise ValueError("EA requires a quantitative English instruction")
            roles = {"source": source, "gt": target, "candidate": candidate}
            sheets = [sheet for role, frames in roles.items() for sheet in _sheets(frames, role.upper())]
            timing = protocol["timing"] + f" Requested onset in seconds: {onset / 24:.6f}."
            prompt = "\n".join((protocol["COMMON"], timing, protocol["EA"] + instruction))
            counts = dict.fromkeys(roles, 96)
        else:
            raise ValueError("Expected 'ea' or 'pc'")

        if self.backend == "qwen":
            text, usage = _qwen(self.loaded, sheets, prompt)
        else:
            text, usage = _openai(self.model, self.effort, sheets, prompt, protocol["SCHEMA"])
        return dict(_answer(text), axis=axis, backend=self.backend, judge=self.model,
                    effort=self.effort, usage=usage, frame_counts=counts, sheets=len(sheets),
                    prompt=prompt)
