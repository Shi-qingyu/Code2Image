"""Prepare the shared reference, frozen control and enhanced caption on disjoint GPUs."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import traceback

from . import experiment, model_batch
from .. import genesis_pipeline as pipeline, sam3d_backend, segmentation
from ..runtime import run_worker, write_json


def shards(devices, width, jobs, work):
    """A GPU belongs to exactly one worker for the duration of the current pass."""
    if not jobs:
        return
    groups = [devices[i:i + width] for i in range(0, len(devices), width)]
    if len(groups[-1]) != width:
        raise ValueError(f"GPU group size {width} must divide {len(devices)}")
    groups = groups[:len(jobs)]
    with ThreadPoolExecutor(max_workers=len(groups)) as pool:
        futures = [pool.submit(work, group, jobs[i::len(groups)]) for i, group in enumerate(groups)]
        for future in futures:
            try:
                future.result()
            except Exception:
                # Each item has its own success marker. Keep the other shards and
                # let the caller report all missing jobs, including this shard.
                traceback.print_exc()


def draft_root(folder, task):
    return folder / "cases" / task["id"] / "genesis"


def done(folder, stage, artifact):
    path = folder / artifact
    return (folder / f"{stage}.done.json").is_file() and path.is_file() and path.stat().st_size > 0


def prepare(args, suites):
    # No grading annotations, answers or enhanced captions are supplied to
    # the other generation arms. Every H3 seed shares the same reference.
    cases = [(draft_root(folder, t), t["caption"]) for folder, spec in suites
             for t in spec["tasks"]]
    physics = bool({"static", "guided"}.intersection(args.arms))
    if not physics and "enhanced" not in args.arms:
        return []
    remote = args.vlm_backend == "gpt" or args.vlm_url
    opts = {k: getattr(args, k) for k in (
        "vlm_backend", "vlm_model", "vlm_api", "vlm_url", "vlm_timeout", "vlm_effort",
        "qwen_model", "image_steps", "cpu_offload", "repairs", "sam3_model", "sam3d_python",
        "genesis_python", "controls", "save_gaussians", "model", "steps", *pipeline.DEFAULTS)}
    opts.update(seed=args.draft_seed, plan=None, mask={}, program=None, start_at="simulate", camera=None)
    for folder, caption in cases:
        folder.mkdir(parents=True, exist_ok=True)
        write_json(folder / "inference.json", {k: caption if k == "prompt" else opts[k]
                                               for k in pipeline.DEFAULTS})

    failures = []
    live = cases

    def wave(name, stages, inputs, width=1):
        pending = []
        for folder, caption in inputs:
            for stage, artifact in stages.items():
                if not done(folder, stage, artifact):
                    pending.append(dict(out=str(folder), caption=caption, stage=stage, artifact=artifact))
        if not pending:
            return inputs
        if name in ("text", "plan", "program") and args.vlm_backend == "gpt":
            from ..gpt import Client
            Client(model=args.vlm_model, base_url=args.vlm_url, api=args.vlm_api or "responses",
                   timeout=args.vlm_timeout, effort=args.vlm_effort)
        print(f"[prepare] {name} · {len(pending)} jobs · {width} GPU(s) per worker", flush=True)

        def worker(group, items):
            job = dict(options=dict(opts, devices=group), items=items)
            cwd = pipeline.ROOT
            if name == "image":
                executable = args.qwen_python
            elif name == "segment":
                executable = args.sam3_python or segmentation.default_python(group[0])
            elif name == "reconstruct":
                cwd, config, executable = sam3d_backend.installation(
                    args.sam3d_repo, args.sam3d_config, args.sam3d_python)
                job["options"]["sam3d_config"] = str(config)
            elif name in ("simulate", "render") or remote:
                # API credentials stay in the launcher. Simulation and rendering
                # use the normal isolated single-scene worker environments.
                return model_batch.run(job)
            else:
                executable = args.vlm_python or args.qwen_python
            run_worker(executable, "bench.model_batch", job, ",".join(group), cwd=cwd)

        shards(args.devices, width, pending, worker)
        for item in pending:
            if not done(Path(item["out"]), item["stage"], item["artifact"]):
                failures.append(dict(stage=item["stage"], folder=item["out"]))
        primary = next(iter(stages))
        return [(folder, caption) for folder, caption in inputs if done(folder, primary, stages[primary])]

    text = {}
    if physics:
        text["rewrite"] = "image_prompt.txt"
    if "enhanced" in args.arms:
        text["enhanced"] = "enhanced.txt"
    live = wave("text", text, live, args.vlm_gpus)
    if not physics:
        return failures
    for stage, artifact in (
        ("image", "reference.png"), ("plan", "plan.json"), ("segment", "masks/index.json"),
        ("reconstruct", "scene.json"), ("program", "physics.phys"),
        ("simulate", "events.json"), ("render", "reference.mp4")
    ):
        live = wave(stage, {stage: artifact}, live, args.vlm_gpus if stage in ("plan", "program") else 1)

    if "static" in args.arms:
        for folder, _ in live:
            source, target = folder / "reference.mp4", folder / "frozen.mp4"
            if target.is_file() and target.stat().st_size and target.stat().st_mtime_ns >= source.stat().st_mtime_ns:
                continue
            try:
                experiment._freeze(source, target, args.seconds * args.fps, args.fps)
            except (OSError, ValueError, RuntimeError, StopIteration) as exc:
                failures.append(dict(stage="static", folder=str(folder), error=str(exc)))
    return failures
