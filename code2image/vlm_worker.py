"""Run local Transformers vision-language inference in a separate torch environment."""

import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


def complete(instructions, prompt, *, model, python, device, seed, timeout, image):
    from .runtime import worker_environment

    if not Path(model).is_dir():
        raise FileNotFoundError(f"Missing local VLM directory: {model}. Set --planner-model")
    env = worker_environment(python, device)
    env.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_PROGRESS_BARS="1")
    print(f"Local VLM: {model} ({'cuda' if device else 'cpu'})", flush=True)
    with TemporaryDirectory() as tmp:
        result = Path(tmp) / "result.json"
        request = dict(model=model, instructions=instructions, prompt=prompt,
                       image=str(image), seed=seed, result=str(result))
        try:
            subprocess.run([python, str(Path(__file__).resolve())], env=env, check=True,
                           timeout=timeout, input=json.dumps(request), text=True)
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"Transformers VLM worker failed (exit {exc.returncode})") from exc
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError("VLM timed out. Increase --coding-timeout") from exc
        reply = json.loads(result.read_text(encoding="utf-8"))
    return reply["text"], {"model": model, "seed": seed, "api": "transformers",
                           "usage": reply["usage"]}


def _infer(model, instructions, prompt, image, seed, result):
    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    device = "cuda" if os.environ.get("CUDA_VISIBLE_DEVICES") else "cpu"
    dtype = torch.float32 if device == "cpu" else "auto"
    torch.manual_seed(seed)
    processor = AutoProcessor.from_pretrained(model, local_files_only=True)
    messages = [{"role": "system", "content": instructions},
                {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    with Image.open(image) as source:
        inputs = processor(text=text, images=source.convert("RGB"), return_tensors="pt")
    network = AutoModelForImageTextToText.from_pretrained(
        model, dtype=dtype, local_files_only=True).to(device).eval()
    with torch.inference_mode():
        tokens = network.generate(**inputs.to(device), max_new_tokens=1536, do_sample=False)
    length = inputs["input_ids"].shape[1]
    answer = processor.batch_decode(tokens[:, length:], skip_special_tokens=True)[0]
    usage = {"input_tokens": length, "output_tokens": tokens.shape[1] - length}
    Path(result).write_text(json.dumps(dict(text=answer, usage=usage)), encoding="utf-8")


if __name__ == "__main__":
    _infer(**json.load(sys.stdin))
