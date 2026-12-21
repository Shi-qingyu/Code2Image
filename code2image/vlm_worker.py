"""Run local Transformers vision-language inference in a separate torch environment."""

import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


def complete(instructions, prompt, *, model, python, device, seed, timeout, image=None,
             max_new_tokens=1536, multimodal_template=False):
    from .runtime import worker_environment

    if not Path(model).is_dir():
        option = "--vlm-model" if multimodal_template else "--planner-model"
        raise FileNotFoundError(f"Missing local VLM directory: {model}. Set {option}")
    env = worker_environment(python, device)
    env.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_PROGRESS_BARS="1")
    print(f"Local VLM: {model} ({'cuda' if device else 'cpu'})", flush=True)
    with TemporaryDirectory() as tmp:
        result = Path(tmp) / "result.json"
        request = dict(model=model, instructions=instructions, prompt=prompt,
                       image=str(image) if image is not None else None, seed=seed, result=str(result),
                       max_new_tokens=max_new_tokens, multimodal_template=multimodal_template)
        try:
            subprocess.run([python, str(Path(__file__).resolve())], env=env, check=True,
                           timeout=timeout, input=json.dumps(request), text=True)
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"Transformers VLM worker failed (exit {exc.returncode})") from exc
        except subprocess.TimeoutExpired as exc:
            option = "--vlm-timeout" if multimodal_template else "--coding-timeout"
            raise RuntimeError(f"VLM timed out. Increase {option}") from exc
        reply = json.loads(result.read_text(encoding="utf-8"))
    return reply["text"], {"model": model, "seed": seed, "api": "transformers",
                           "usage": reply["usage"]}


def load_local(model, multimodal_template=True):
    """Load one processor and model for all jobs assigned to this GPU group."""
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    device = "cuda" if os.environ.get("CUDA_VISIBLE_DEVICES") else "cpu"
    dtype = torch.float32 if device == "cpu" else "auto"
    processor = AutoProcessor.from_pretrained(model, local_files_only=True)
    kwargs = {"device_map": "auto"} if device == "cuda" and multimodal_template else {}
    network = AutoModelForImageTextToText.from_pretrained(
        model, dtype=dtype, local_files_only=True, **kwargs).eval()
    if not kwargs:
        network.to(device)
    return processor, network, device


def predict(loaded, instructions, prompt, image, seed, max_new_tokens=4096,
            multimodal_template=True):
    import torch
    from PIL import Image

    processor, network, device = loaded
    torch.manual_seed(seed)
    content = [{"type": "text", "text": prompt}]
    rgb = None
    if image is not None:
        with Image.open(image) as source:
            rgb = source.convert("RGB")
        content.insert(0, {"type": "image", "image": rgb} if multimodal_template else {"type": "image"})
    messages = [{"role": "system", "content": instructions}, {"role": "user", "content": content}]
    if multimodal_template:
        inputs = processor.apply_chat_template(
            messages, tokenize=True, enable_thinking=False, add_generation_prompt=True,
            return_dict=True, return_tensors="pt")
    else:
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=text, images=rgb, return_tensors="pt")
    with torch.inference_mode():
        tokens = network.generate(**inputs.to(device), max_new_tokens=max_new_tokens, do_sample=False)
    length = inputs["input_ids"].shape[1]
    answer = processor.batch_decode(tokens[:, length:], skip_special_tokens=True)[0]
    usage = {"input_tokens": length, "output_tokens": tokens.shape[1] - length}
    return answer, usage


def _infer(model, instructions, prompt, image, seed, result, max_new_tokens=1536,
           multimodal_template=False):
    loaded = load_local(model, multimodal_template)
    answer, usage = predict(loaded, instructions, prompt, image, seed, max_new_tokens, multimodal_template)
    Path(result).write_text(json.dumps(dict(text=answer, usage=usage)), encoding="utf-8")


if __name__ == "__main__":
    _infer(**json.load(sys.stdin))
