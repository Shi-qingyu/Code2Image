"""Paired end-to-end generation on VideoPhy-1, PhyWorldBench and PhyGenBench."""

import argparse
import json
import os
from pathlib import Path
import sys
import time

import imageio_ffmpeg

from . import datasets, experiment, h3, inference, paired_report, prepare, upstream, videophy
from .inference import positive
from .. import genesis_pipeline as pipeline, gpt
from ..runtime import run_worker, write_json


ARMS = ("h3", "enhanced", "static", "guided")
STAGES = ("plan", "prepare", "infer", "generate", "score", "report", "export", "collect", "all")


def options(argv=None):
    p = argparse.ArgumentParser(prog="bash scripts/run_physics_bench_8gpu.sh", description=__doc__)
    p.add_argument("benchmark", choices=(*datasets.SUBSETS, "all"))
    p.add_argument("stage", nargs="?", choices=STAGES, default="all",
                   help="infer includes prepare, generate reuses existing references")
    p.add_argument("--out", type=Path, default=Path("outputs/physics_bench"),
                   help="root, one directory per benchmark")
    p.add_argument("--data", type=Path, help="local dataset path for a single benchmark")
    p.add_argument("--cache", type=Path, default=Path("outputs/benchmark_data"))
    p.add_argument("--subset", default="all", choices=("all", "rigid8", "solid", "pilot28", "mechanics"))
    p.add_argument("--variant", choices=(*datasets.VARIANTS, "all"),
                   help="PhyWorldBench prompt type (default all, event for pilot28)")
    p.add_argument("--limit", type=positive, help="first N selected prompts per benchmark")
    p.add_argument("--arms", choices=ARMS, nargs="+", default=list(ARMS))
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44], help="paired H3 seeds")
    p.add_argument("--draft-seed", type=int, default=42, help="one shared reference per prompt")
    p.add_argument("--seconds", type=int, choices=range(4, 16), default=5)
    p.add_argument("--width", type=positive, default=1024)
    p.add_argument("--fps", type=positive, default=24)
    p.add_argument("--vlm-gpus", type=positive, default=2, help="GPUs per Qwen planner replica")
    pipeline.add_model_options(p, batch=True)
    gpu = inference.add_h3_options(p)
    gpu.add_argument("--t2va-url", help="existing FL2VA server (no /v1)")
    judge = p.add_argument_group("Video scoring")
    judge.add_argument("--results", type=Path, help="collect upstream results from ROOT/ARM/SEED")
    judge.add_argument("--judge", choices=("auto", "qwen"), default="auto",
                       help="auto uses official VideoCon for VideoPhy and local Qwen for both other suites")
    judge.add_argument("--judge-model", default=os.getenv("JUDGE_MODEL", str(pipeline.VLM)))
    judge.add_argument("--judge-python", default=os.getenv("JUDGE_PYTHON"),
                       help="local Qwen interpreter, defaults to the VLM or image interpreter")
    judge.add_argument("--judge-gpus", type=positive, default=2, help="GPUs per Qwen judge replica")
    judge.add_argument("--judge-frames", type=positive, help="uniform frames per video for local Qwen")
    judge.add_argument("--videophy-repo", type=Path, default=os.getenv("VIDEOPHY_REPO", "third_party/videophy"))
    judge.add_argument("--checkpoint", type=Path, default=os.getenv("VIDEOPHY_CKPT", "models/videocon_physics"))
    judge.add_argument("--videophy-python", default=os.getenv("VIDEOPHY_PYTHON", ".venv-videophy/bin/python"))
    judge.add_argument("--batch-size", type=positive, default=1, help="batch size per VideoCon worker")
    args = p.parse_args(argv)
    args.devices = [d.strip() for d in args.devices.split(",") if d.strip()]
    args.out = args.out.expanduser().resolve()
    if args.stage == "collect" and args.benchmark not in ("phyworldbench", "phygenbench"):
        p.error("collect takes phyworldbench or phygenbench. Use score for VideoPhy.")
    if args.results and args.stage != "collect":
        p.error("--results requires collect")
    if args.stage not in ("plan", "report", "export", "collect"):
        if not args.devices or len(args.devices) != len(set(args.devices)):
            p.error("provide distinct GPUs in --devices")
        if args.stage in ("generate", "infer", "all") and len(args.devices) % args.tp:
            p.error("--tp must divide the number of devices")
    if args.benchmark == "all" and (args.data or args.subset != "all"):
        p.error("use a single benchmark with --data or --subset")
    if args.variant is not None and args.benchmark not in ("all", "phyworldbench"):
        p.error("--variant is specific to phyworldbench")
    if args.judge_frames and args.judge_frames < 3:
        p.error("use at least 3 judge frames")
    if len(set(args.seeds)) != len(args.seeds) or min(args.seeds + [args.draft_seed]) < 0:
        p.error("use distinct nonnegative H3 seeds and a nonnegative draft seed")
    if len(set(args.arms)) != len(args.arms):
        p.error("duplicate generation arms")
    args.variant = args.variant or ("event" if args.subset == "pilot28" else "all")
    for k, default in pipeline.DEFAULTS.items():
        if getattr(args, k, None) is None:
            setattr(args, k, default)
    if args.width % 32 or args.repairs < 0 or not 0 < args.particle_size < 1e8:
        p.error("invalid width (multiple of 32), repairs or particle size")
    if args.mpm_bounds and any(not a < b for a, b in zip(args.mpm_bounds[:3], args.mpm_bounds[3:])):
        p.error("invalid MPM bounds")
    if args.vlm_backend == "gpt":
        args.vlm_model = args.vlm_model or os.getenv("OPENAI_MODEL") or gpt.DEFAULT_MODEL
    else:
        pipeline._configure_vlm(args, ())
    return args


def _plan(args, name):
    tasks = datasets.tasks(name, args.data, args.cache, args.subset, args.variant)[:args.limit]
    # Freeze generation settings and actual captions. Never serialize credentials
    # or send evaluation annotations to a generator.
    settings = {key: getattr(args, key) for key in (
        "width", "fps", "draft_seed", "vlm_backend", "vlm_model", "vlm_api", "vlm_effort",
        "qwen_model", "image_steps", "sam3_model", "backend", "substeps", "grid_density",
        "particle_size", "mpm_bounds", "neighbors", "controls", "save_gaussians")}
    settings.update(sam3d_repo=str(args.sam3d_repo), sam3d_config=args.sam3d_config)
    return dict(format=1, benchmark=name, subset=args.subset, tasks=tasks, seeds=args.seeds,
                arms=args.arms, model=args.model, seconds=args.seconds, steps=args.steps,
                reference_prefix=h3.REFERENCE_PREFIX, generation=settings)


def suites_for(args):
    names = list(datasets.SUBSETS) if args.benchmark == "all" else [args.benchmark]
    suites = []
    for name in names:
        folder = args.out / name
        path = folder / "plan.json"
        if args.stage in ("generate", "score", "report", "export", "collect"):
            spec = json.loads(path.read_text("utf-8"))
            if spec["benchmark"] != name or spec["format"] != 1:
                raise ValueError(f"Unexpected benchmark plan at {path}")
        else:
            spec = _plan(args, name)
            experiment.save_plan(folder, spec)
        n = len(spec["tasks"]) * len(spec["seeds"]) * len(spec["arms"])
        print(f"{name}: {len(spec['tasks'])} prompts, {n} H3 videos, plan {path}", flush=True)
        suites.append((folder, spec))
    return suites


def rows(folder, spec):
    for task in spec["tasks"]:
        draft = prepare.draft_root(folder, task)
        for seed in spec["seeds"]:
            for arm in spec["arms"]:
                base = draft.parent / str(seed)
                reference = {"guided": "reference.mp4", "static": "frozen.mp4"}.get(arm)
                yield dict(id=task["id"], arm=arm, seed=seed, caption=task["caption"],
                           reference=str(draft / reference) if reference else None,
                           video=str(base / f"{arm}.mp4"), result=str(base / f"{arm}.score.json"))


def _exists(path):
    return path.is_file() and path.stat().st_size > 0


def _request(row, spec):
    draft = Path(row["video"]).parents[1] / "genesis"
    if row["reference"]:
        if not prepare.done(draft, "render", "reference.mp4") or not _exists(Path(row["reference"])):
            raise FileNotFoundError(f"Missing completed reference {row['reference']}")
    params = inference.request(row, spec)
    if row["arm"] == "enhanced":
        if not prepare.done(draft, "enhanced", "enhanced.txt"):
            raise FileNotFoundError(f"Missing enhanced caption in {draft}")
        params["caption"] = (draft / "enhanced.txt").read_text("utf-8").strip()
    return params


def generate(args, suites):
    # One service across all datasets, then release all GPUs before switching
    # checkpoints. H3 distributes each request across TP and Ulysses ranks.
    models = {spec["model"] for _, spec in suites}
    if len(models) != 1:
        raise ValueError("Use separate invocations for plans with different H3 models")
    args.model = models.pop()
    failures = []
    for variant, arms in (("fl2va", ("h3", "enhanced")), ("ref2va", ("static", "guided"))):
        pending = []
        for folder, spec in suites:
            if spec["reference_prefix"] != h3.REFERENCE_PREFIX:
                raise ValueError(f"Reference instructions changed since {folder}/plan.json")
            for row in rows(folder, spec):
                path = Path(row["video"])
                if row["arm"] not in arms or _exists(path):
                    continue
                try:
                    pending.append((path, _request(row, spec)))
                except FileNotFoundError as exc:
                    failures.append(dict(video=str(path), error=str(exc)))
        if not pending:
            continue
        with inference.server(args, variant) as url:
            for i, (path, params) in enumerate(pending, 1):
                path.parent.mkdir(parents=True, exist_ok=True)
                print(f"[{variant} {i}/{len(pending)}] {path}", flush=True)
                started = time.monotonic()
                try:
                    inference.generate_video(args, url, path, params)
                except (OSError, ValueError, RuntimeError) as exc:
                    failures.append(dict(video=str(path), error=str(exc)))
                    print(f"{path} failed: {exc}", file=sys.stderr)
                    continue
                write_json(path.with_suffix(".timing.json"), dict(elapsed_seconds=time.monotonic() - started))
    return failures


def _judge_spec(args, name):
    if name == "videophy" and args.judge == "auto":
        return dict(judge="VideoCon-Physics", checkpoint=str(args.checkpoint.resolve()))
    default_frames = dict(phyworldbench=8, phygenbench=32, videophy=16)
    return dict(judge=f"local-qwen-{name}-v1", model=args.judge_model,
                frames=args.judge_frames or default_frames[name])


def _score(args, folder, spec, items):
    config = _judge_spec(args, spec["benchmark"])
    path = folder / "judge.json"
    if (path.exists() and json.loads(path.read_text("utf-8")) != config
            and any(_exists(Path(r["result"])) for r in items)):
        raise ValueError(f"Judge differs from {path}. Do not mix scoring protocols.")
    write_json(path, config)
    pending = [r for r in items if _exists(Path(r["video"])) and paired_report.read_score(r)[0] != "scored"]
    if not pending:
        return
    official = config["judge"] == "VideoCon-Physics"
    by_id = {task["id"]: task for task in spec["tasks"]}

    def worker(group, shard):
        if official:
            values = videophy.evaluate(shard, args.videophy_repo.resolve(), args.checkpoint.resolve(),
                                       args.videophy_python, group[0], args.batch_size)
            for row, result in zip(shard, values, strict=True):
                pc, sa = result["pc"], result["sa"]
                path = Path(row["result"])
                tmp = path.with_suffix(".tmp")
                write_json(tmp, dict(scores=dict(PC=pc, SA=sa, Avg=(pc + sa) / 2), details=config))
                tmp.replace(path)
        else:
            jobs = [dict(task=by_id[r["id"]], video=r["video"], result=r["result"]) for r in shard]
            job = dict(benchmark=spec["benchmark"], model=config["model"], frames=config["frames"],
                       items=jobs, ffmpeg=imageio_ffmpeg.get_ffmpeg_exe())
            run_worker(args.judge_python or args.vlm_python or args.qwen_python,
                       "bench.physics_judge", job, ",".join(group))

    print(f"Scoring {len(pending)} videos with {config['judge']}", flush=True)
    prepare.shards(args.devices, 1 if official else args.judge_gpus, pending, worker)


def report(args, folder, spec):
    items = list(rows(folder, spec))
    if args.stage == "collect":
        root = args.results.expanduser().resolve() if args.results else folder / "export"
        upstream.attach(root, spec, items)
        folder = folder / "upstream"
        judge = "upstream-" + spec["benchmark"]
    else:
        if args.stage != "report":
            _score(args, folder, spec, items)
        path = folder / "judge.json"
        judge = json.loads(path.read_text("utf-8"))["judge"] if path.exists() else "unscored"
    return paired_report.summarize(folder, dict(spec, judge=judge), items)


def export(folder, spec):
    """Build stable per-arm, per-seed links for the upstream evaluators."""
    missing = []
    manifests = {}
    for row in rows(folder, spec):
        path = Path(row["video"])
        if not _exists(path):
            missing.append(dict(video=str(path)))
            continue
        dst = folder / "export" / row["arm"] / str(row["seed"])
        dst.mkdir(parents=True, exist_ok=True)
        key = row["id"]
        if spec["benchmark"] == "phygenbench":
            key = f"output_video_{int(key.removeprefix('pg'))}"
        link = dst / f"{key}.mp4"
        if spec["benchmark"] == "videophy":
            manifests.setdefault(dst, []).append((str(link), row["caption"]))
        if link.is_symlink() and link.resolve() == path:
            continue
        link.symlink_to(path)
    for dst, records in manifests.items():
        videophy._write(dst / "videos.csv", records)
    return missing


def main(argv=None):
    args = options(argv)
    suites = suites_for(args)
    errors = []
    if args.stage in ("prepare", "infer", "all"):
        errors.extend(prepare.prepare(args, suites))
    if args.stage in ("infer", "generate", "all"):
        errors.extend(generate(args, suites))
    if args.stage == "export":
        for folder, spec in suites:
            errors.extend(export(folder, spec))
    if args.stage in ("score", "report", "all", "collect"):
        summaries = []
        for folder, spec in suites:
            summary = report(args, folder, spec)
            summaries.append(summary)
            for arm, c in summary["coverage"].items():
                if c["scored"] < c["expected"]:
                    errors.append(dict(benchmark=spec["benchmark"], arm=arm,
                                       missing=c["expected"] - c["scored"]))
        destination = args.out if args.benchmark == "all" else suites[0][0]
        if args.stage == "collect":
            destination = destination / "upstream"
        paired_report.comparison_table(destination / "comparison.csv", summaries)
        print(f"Paired comparisons: {destination / 'comparison.csv'}")
    if args.stage != "plan":
        log = args.out / f"{args.benchmark}.{args.stage}.failures.json"
        write_json(log, errors)
        if errors and args.stage != "report":
            raise RuntimeError(f"Run incomplete. See {log} and per-stage logs. Rerun to resume.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as exc:
        sys.exit(f"Physics benchmark: {exc}")
