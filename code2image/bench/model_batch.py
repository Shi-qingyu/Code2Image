"""One process per GPU group and stage, with weights reused across prompts.

This module also runs under the Qwen, SAM 3 and SAM 3D interpreters. Keep
launcher-only dependencies (including PyBullet) out of these imports.
"""

import json
from pathlib import Path
import sys
import time
import traceback
from types import SimpleNamespace

from ..runtime import write_json


ENHANCE = """Rewrite the supplied text as a precise prompt for one continuous video.
Preserve the user's language, subjects, quantities, setting, physical conditions
and event order, even when they intentionally violate physics. Clarify visible
motion, contact, timing and camera framing consistent with those conditions.
Do not invent new events, subjects, numeric parameters, captions or cuts.
Return only a JSON object with one nonempty string field "video_prompt"."""


def _vlm(args, stage):
    from .. import genesis_planning as planning

    if stage == "rewrite":
        text = planning.first_frame_prompt(args)
        (args.out / "image_prompt.txt").write_text(text + "\n", encoding="utf-8")
    elif stage == "enhanced":
        def decode(source):
            data = json.loads(source)
            text = data.get("video_prompt") if isinstance(data, dict) else None
            if not isinstance(text, str) or not text.strip():
                raise ValueError("expected a nonempty video_prompt string")
            return text.strip()

        text = planning._ask(args, stage, ENHANCE, args.prompt, decode, image=None)[1]
        (args.out / "enhanced.txt").write_text(text + "\n", encoding="utf-8")
    elif stage == "plan":
        write_json(args.out / "plan.json", planning.understand(args))
    elif stage == "program":
        scene = json.loads((args.out / "scene.json").read_text("utf-8"))
        source, _ = planning.author(args, scene)
        (args.out / "physics.phys").write_text(source + "\n", encoding="utf-8")
    else:
        raise ValueError(f"Unknown VLM stage {stage}")


def _load(stage, args):
    if stage == "image":
        from ..qwen21_worker import load_pipeline
        return load_pipeline(args.qwen_model, args.cpu_offload)
    if stage == "segment":
        from ..segmentation import load_tracker
        return load_tracker(args.sam3_model, "cuda")
    if stage == "reconstruct":
        from ..sam3d_backend import load_model
        return load_model(args.sam3d_config)
    if stage in ("rewrite", "enhanced", "plan", "program"):
        if args.vlm_backend == "gpt":
            from ..gpt import Client
            args.gpt_client = Client(model=args.vlm_model, base_url=args.vlm_url,
                                     api=args.vlm_api or "responses", timeout=args.vlm_timeout,
                                     effort=args.vlm_effort)
        elif not args.vlm_url:
            from .. import vlm_worker
            loaded = vlm_worker.load_local(args.vlm_model)

            def complete(instructions, prompt, image):
                text, usage = vlm_worker.predict(loaded, instructions, prompt, image, args.seed)
                return text, dict(model=args.vlm_model, seed=args.seed, api="transformers", usage=usage)

            args.local_complete = complete
    return None


def _one(args, stage, model):
    out = args.out
    image = out / "reference.png"
    if stage == "image":
        from ..qwen21_worker import generate, scene_job
        text = (out / "image_prompt.txt").read_text("utf-8").strip()
        job = scene_job(args, text, image)
        write_json(out / "image.request.json", job)
        generate(job, pipe=model)
    elif stage == "segment":
        from ..segmentation import prepare_masks
        plan = json.loads((out / "plan.json").read_text("utf-8"))
        boxes = {o["id"]: o["bbox_2d"] for o in plan["objects"] if o["reconstruct"]}
        masks = prepare_masks(image, boxes, out / "masks", model=args.sam3_model, loaded=model)
        write_json(out / "masks/index.json", {k: str(v) for k, v in masks.items()})
    elif stage == "reconstruct":
        from ..genesis_reconstruction import reconstruct
        plan = json.loads((out / "plan.json").read_text("utf-8"))
        masks = json.loads((out / "masks/index.json").read_text("utf-8"))
        reconstruct(dict(out=out, image=image, masks=masks, plan=plan, config=args.sam3d_config,
                         seed=args.seed, width=args.width, height=args.width * 9 // 16,
                         fps=args.fps, frames=args.fps * args.seconds), model=model)
    elif stage in ("simulate", "render"):
        # Genesis must initialize in a fresh interpreter per scene. The launcher
        # reuses the same compiler, entry point and renderer as scripts/run_genesis.sh.
        from .. import genesis_pipeline as pipeline
        if stage == "simulate":
            pipeline._simulate(args, pipeline._program(args))
        else:
            pipeline._render(args)
    else:
        _vlm(args, stage)


def run(job):
    args = SimpleNamespace(**job["options"])
    model = _load(job["items"][0]["stage"], args)
    for i, item in enumerate(job["items"], 1):
        args.out = Path(item["out"])
        args.prompt = item["caption"]
        stage = item["stage"]
        start = time.monotonic()
        print(f"[{i}/{len(job['items'])}] {stage} {args.out}", flush=True)
        try:
            _one(args, stage, model)
            output = args.out / item["artifact"]
            if not output.is_file() or not output.stat().st_size:
                raise RuntimeError(f"{stage} did not produce {output}")
        except Exception:
            error = traceback.format_exc()
            print(error, file=sys.stderr, flush=True)
            (args.out / f"{stage}.error.log").write_text(error, encoding="utf-8")
            continue
        marker = args.out / f"{stage}.done.json"
        tmp = marker.with_suffix(".tmp")
        write_json(tmp, dict(elapsed_seconds=time.monotonic() - start, artifact=item["artifact"]))
        tmp.replace(marker)
        (args.out / f"{stage}.error.log").unlink(missing_ok=True)


if __name__ == "__main__":
    run(json.load(sys.stdin))
