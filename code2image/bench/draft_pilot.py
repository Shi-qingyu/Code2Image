"""Paired tabletop draft study. The default stage never submits a generation."""

import argparse
import csv
import json
import os
from pathlib import Path
import random
from statistics import fmean

from ..full import _video_info
from ..runtime import write_json
from . import draft_complex, draft_events, draft_flow, draft_render, draft_report, draft_world, h3, inference
from .experiment import save_plan


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", default="prepare",
                        choices=("plan", "prepare", "generate", "flow", "report"))
    parser.add_argument("--out", type=Path, default=Path("outputs/draft_smoke"))
    parser.add_argument("--suite", choices=("smoke", "pilot", "complex"), default="smoke")
    parser.add_argument("--resimulate", action="store_true", help="recompute complex scenes with Genesis")
    parser.add_argument("--limit", type=inference.positive)
    parser.add_argument("--width", type=inference.positive, default=512)
    parser.add_argument("--modes", nargs="+", choices=sorted(set(draft_render.PILOT + draft_render.SMOKE)))
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--target", choices=("cycles", "none"))
    parser.add_argument("--samples", type=inference.positive, default=64, help="Cycles target samples")
    parser.add_argument("--genesis-python", default=os.getenv("GENESIS_PYTHON", ".venv-genesis/bin/python"))
    parser.add_argument("--backend", choices=("gpu", "cpu"), default="cpu")
    parser.add_argument("--blender", default=os.getenv("BLENDER", "blender"))
    parser.add_argument("--three-dir", type=Path, default=Path("outputs/draft_renderability/tools"),
                        help="npm install prefix containing three and @resvg/resvg-js")
    parser.add_argument("--flow-backend", help="trusted local module:factory for frozen forward passes")
    parser.add_argument("--sigmas", nargs="+", type=float, default=[.15, .5, .85])
    parser.add_argument("--baseline", default="static", help="static, unconditioned, none, or a draft name")
    parser.add_argument("--target-dir", type=Path, help="independent aligned targets <scene>.mp4 for flow")
    inference.add_h3_options(parser)
    args = parser.parse_args(argv)
    args.devices = [x.strip() for x in args.devices.split(",") if x.strip()]
    if args.width < 128 or args.width % 32:
        parser.error("--width must be a multiple of 32 and at least 128")
    if args.stage == "flow" and not args.flow_backend:
        parser.error("flow requires --flow-backend module:factory with access to frozen model velocities")
    return args


def make_plan(args):
    pilot = args.suite == "pilot"
    complex_suite = args.suite == "complex"
    if args.resimulate and not complex_suite:
        raise ValueError("--resimulate applies only to --suite complex")
    tasks = list(draft_complex.tasks()) if complex_suite else list(draft_world.tasks())[:20 if pilot else 2]
    modes = args.modes or list(draft_render.SMOKE if args.suite == "smoke" else draft_render.PILOT)
    if complex_suite and set(modes) & {"gray", "textured"}:
        raise ValueError("For complex scenes use the six pilot modes or flat")
    seeds = args.seeds or ([42, 43, 44] if pilot else [42])
    if len(set(modes)) != len(modes) or len(set(seeds)) != len(seeds) or min(seeds) < 0:
        raise ValueError("Choose unique modes and distinct nonnegative seeds")
    fixture = draft_complex.FIXTURE if complex_suite else draft_world.FIXTURE
    return dict(version=1, suite=args.suite, tasks=tasks[:args.limit], modes=modes, seeds=seeds, seconds=4, fps=24,
                width=args.width, target=args.target or ("none" if args.suite == "smoke" else "cycles"),
                samples=args.samples, backend=args.backend, model=args.model, steps=args.steps,
                reference_prefix=h3.REFERENCE_PREFIX,
                fixture_sha256=None if args.resimulate else draft_render.digest(fixture))


def jobs(out, plan):
    for task in plan["tasks"]:
        folder = out / "cases" / task["id"]
        for seed in plan["seeds"]:
            for mode in plan["modes"]:
                params = dict(model=plan["model"], caption=task["prompt"], seed=seed,
                              seconds=plan["seconds"], steps=plan["steps"],
                              reference=folder / f"{mode}.mp4", reference_prefix=plan["reference_prefix"])
                yield task, mode, params, folder / str(seed) / f"{mode}.mp4"


def prepare(args, plan):
    from .draft_metrics import measure

    checks = {}
    for task in plan["tasks"]:
        folder = args.out / "cases" / task["id"]
        folder.mkdir(parents=True, exist_ok=True)
        if not (folder / "world.json").exists():
            draft_world.build(task, folder, plan["width"], args.genesis_python, plan["backend"],
                              resimulate=args.resimulate)
        modes = plan["modes"] + (["target"] if plan["target"] == "cycles" else [])
        for mode in modes:
            draft_render.render(folder, mode, blender=args.blender, samples=plan["samples"],
                                three_dir=args.three_dir)
        alignment = draft_render.alignment(folder, modes)
        world = json.loads((folder / "world.json").read_text())
        checks[task["id"]] = {}
        for mode in modes:
            tracking = None
            if mode not in ("depth", "workbench", "gray"):
                tracking = measure(world, folder / f"{mode}.mp4")
                tracking.update(draft_events.measure(world, folder / f"{mode}.mp4"))
            checks[task["id"]][mode] = dict(alignment=alignment[mode], color_tracking=tracking)
        draft_render.review(folder, plan["modes"])
    write_json(args.out / "input_checks.json", checks)


def _valid_output(path, params):
    if not path.is_file():
        return False
    request = path.with_suffix(".request.json")
    if (not request.exists() or json.loads(request.read_text()) != h3.payload(**params)
            or path.stat().st_mtime_ns < params["reference"].stat().st_mtime_ns):
        raise ValueError(f"Stale or unmatched result {path}. Use a fresh --out")
    return True


def generate(args, plan):
    pending = []
    for _, mode, params, path in jobs(args.out, plan):
        draft_render.checked(params["reference"].parent, mode)
        if not _valid_output(path, params):
            pending.append((params, path))
    if not pending:
        return
    args.model = plan["model"]
    if not args.ref2va_url and not args.devices:
        raise ValueError("Select local H3 devices or supply --ref2va-url")
    with inference.server(args, "ref2va") as url:
        for params, path in pending:
            path.parent.mkdir(exist_ok=True)
            print(f"Ref2VA {path}", flush=True)
            inference.generate_video(args, url, path, params, verify=_video_info)


def flow(args, plan):
    backend = draft_flow.load_backend(args.flow_backend)
    baseline = None if args.baseline == "none" else args.baseline
    protocol = dict(backend=args.flow_backend, model_id=backend.model_id,
                    convention=backend.convention, baseline=baseline, sigmas=args.sigmas,
                    seeds=plan["seeds"], target_dir=str(args.target_dir.resolve()) if args.target_dir else None)
    write_json(args.out / "flow_plan.json", protocol)
    for task in plan["tasks"]:
        folder = args.out / "cases" / task["id"]
        target = (args.target_dir / f"{task['id']}.mp4") if args.target_dir else folder / "target.mp4"
        if not target.is_file():
            raise FileNotFoundError(f"Need an independent target for {task['id']}: {target}")
        if not args.target_dir:
            draft_render.checked(folder, "target")
        world = json.loads((folder / "world.json").read_text())
        draft_render.verify(target, world)
        drafts = {m: folder / f"{m}.mp4" for m in plan["modes"]}
        if baseline == "static":
            # Freeze a common 2D flat reference even if it is not a generation arm.
            for mode in ("flat", "static"):
                draft_render.render(folder, mode, blender=args.blender, samples=plan["samples"],
                                    three_dir=args.three_dir)
            drafts["static"] = folder / "static.mp4"
        inputs = {name: draft_render.checked(folder, name)["sha256"] for name in drafts}
        target_hash = draft_render.digest(target)
        if target_hash in inputs.values():
            raise ValueError("A draft cannot double as its own target")
        prompt = plan["reference_prefix"] + task["prompt"]
        result = draft_flow.evaluate(backend, target, prompt, drafts, plan["seeds"], args.sigmas, baseline)
        result.update(target=str(target.resolve()), target_sha256=target_hash, drafts=inputs, prompt=prompt,
                      protocol=protocol)
        write_json(folder / "flow.json", result)


def _flow_scores(out, plan):
    """Reject partially replaced protocols. Keep each generation seed paired with its probe."""
    scores = {}
    for task in plan["tasks"]:
        folder = out / "cases" / task["id"]
        path = folder / "flow.json"
        if not path.exists():
            continue
        protocol = json.loads((out / "flow_plan.json").read_text())
        result = json.loads(path.read_text())
        if (result["protocol"] != protocol or protocol["seeds"] != plan["seeds"]
                or result["prompt"] != plan["reference_prefix"] + task["prompt"]
                or result["target_sha256"] != draft_render.digest(Path(result["target"]))):
            raise ValueError(f"Stale flow result {path}. Finish the same protocol for all scenes")
        for name, digest in result["drafts"].items():
            if digest != draft_render.checked(folder, name)["sha256"]:
                raise ValueError(f"Stale flow condition {name} in {path}")
        for seed in plan["seeds"]:
            samples = [s for s in result["samples"] if s["seed"] == seed]
            if [s["sigma"] for s in samples] != protocol["sigmas"]:
                raise ValueError(f"Incomplete flow samples in {path} for seed {seed}")
            for name in plan["modes"]:
                values = [s["scores"][name] for s in samples]
                scores[task["id"], name, seed] = dict(
                    flow_loss=fmean(x["loss"] for x in values),
                    flow_gain=None if protocol["baseline"] is None else fmean(x["gain"] for x in values))
    return scores


def _rating_sheet(out, plan):
    """Generate once. Draft preferences and output ratings are separate observations."""
    clips = {}
    for task, mode, params, path in jobs(out, plan):
        for kind, video in (("draft", params["reference"]), ("output", path)):
            clips[video] = (kind, task["prompt"])
    paths = list(clips)
    random.Random(103).shuffle(paths)
    directory = out / "blind"
    directory.mkdir(exist_ok=True)
    lookup = {}
    for i, path in enumerate(paths):
        name = f"{i:04d}.mp4"
        lookup[name] = path
        link = directory / name
        if path.is_file() and not link.is_symlink():
            link.symlink_to(os.path.relpath(path, directory))
    sheet = directory / "ratings.csv"
    if not sheet.exists():
        with sheet.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["clip", "kind", "prompt", "draft_preference", "appearance", "quality"])
            for name, path in lookup.items():
                writer.writerow([name, *clips[path], "", "", ""])
    ratings = {}
    with sheet.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            path = lookup[row["clip"]]
            if path in ratings or (row["kind"], row["prompt"]) != clips[path]:
                raise ValueError(f"Duplicate or mismatched clip: {row['clip']}")
            fields = ["draft_preference"] if row["kind"] == "draft" else ["appearance", "quality"]
            ratings[path] = {k: float(row[k]) for k in fields if row[k].strip() and path.is_file()}
    return ratings


def report(out, plan):
    from .draft_metrics import measure

    ratings = _rating_sheet(out, plan)
    scores = _flow_scores(out, plan)
    rows = []
    for task, mode, params, video in jobs(out, plan):
        folder = params["reference"].parent
        row = dict(scene=task["id"], mode=mode, seed=params["seed"], status="missing",
                   video=str(video.relative_to(out)))
        rows.append(row)
        if not (folder / f"{mode}.json").exists():
            continue
        record = draft_render.checked(folder, mode)
        row.update(cost_seconds=record["seconds"], **ratings.get(params["reference"], {}))
        row.update(scores.get((task["id"], mode, params["seed"]), {}))
        if _valid_output(video, params):
            world = json.loads((folder / "world.json").read_text())
            measurements = measure(world, video)
            measurements.update(draft_events.measure(world, video))
            row.update(status="scored", **measurements, **ratings.get(video, {}))
    summary = draft_report.summarize(out, plan, rows)
    print(f"{summary['status']['scored']}/{summary['planned']} H3 videos measured. {out}/summary.json")
    return summary


def main(argv=None):
    args = options(argv)
    plan_path = args.out / "plan.json"
    if args.stage in ("plan", "prepare"):
        plan = make_plan(args)
        save_plan(args.out, plan)
        with (args.out / "requests.jsonl").open("w", encoding="utf-8") as stream:
            for task, mode, params, _ in jobs(args.out, plan):
                stream.write(json.dumps(dict(scene=task["id"], mode=mode, request=h3.payload(**params))) + "\n")
        print(f"{len(plan['tasks'])} worlds × {len(plan['modes'])} drafts × {len(plan['seeds'])} seeds")
        if args.stage == "plan":
            return
        prepare(args, plan)
    else:
        plan = json.loads(plan_path.read_text())
        if args.stage == "generate":
            generate(args, plan)
        elif args.stage == "flow":
            flow(args, plan)
    report(args.out, plan)


if __name__ == "__main__":
    main()
