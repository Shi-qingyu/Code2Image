"""Generate a batch of PNGs in the isolated Qwen-Image-2.1 environment."""

import json
import os
import sys


def generate(job):
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    from diffusers import QwenImage21Pipeline

    print(f"Loading Qwen-Image-2.1 from {job['model']}", flush=True)
    pipe = QwenImage21Pipeline.from_pretrained(
        job["model"], torch_dtype=torch.bfloat16, local_files_only=True
    )
    if job["cpu_offload"]:
        pipe.enable_model_cpu_offload()
    else:
        pipe.to("cuda")

    items = job["items"]
    with torch.inference_mode():
        for i, item in enumerate(items, 1):
            print(f"Qwen-Image-2.1 [{i}/{len(items)}] seed={item['seed']} -> {item['path']}",
                  flush=True)
            image = pipe(
                prompt=item["prompt"],
                width=job["width"] if "width" in job else job["size"],
                height=job["height"] if "height" in job else job["size"],
                num_inference_steps=job["steps"],
                generator=torch.Generator("cuda").manual_seed(item["seed"]),
            ).images[0]
            image.save(item["path"], format="PNG")


if __name__ == "__main__":
    generate(json.load(sys.stdin))
