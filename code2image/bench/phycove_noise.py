"""Vary only the H3 draft noise strength on the scored compound edits."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import copy
import csv
import os
from pathlib import Path
from statistics import mean, median
import sys
from tempfile import TemporaryDirectory

from . import h3, inference, phycove_media, phycove_noise_metrics as metrics, phycove_score as score
from .phycove_score_worker import save
from ..video_edit import refine
from ..video_edit.cache import Stage, digest, read

ROOT = Path(__file__).resolve().parents[2]
BATCH = ROOT / "outputs/code2video_editing/bottom53_direct_compound"
STRENGTHS = (0.50, 0.70, 0.80, 0.90, 0.95)
FILES = ["draft_init.json", "output.request.json", "output.mp4"]
METRICS = ("source_mae", "conflict_source_mae", "draft_motion", "ea", "pc")


def options(argv=None):
    p = argparse.ArgumentParser(prog="bash scripts/run_phycove_noise.sh", description=__doc__)
    p.add_argument("--input", type=Path, default=BATCH, help="previously scored 0.50 batch")
    p.add_argument("--out", type=Path, help="default: sibling <input>_noise")
    p.add_argument("--h3-baseline-root", type=Path, default=ROOT / "outputs/h3_phycove")
    p.add_argument("--case", action="append", help="scene/case_id, repeatable")
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--dry-run", action="store_true", help="validate inputs and list work without writing")
    modes.add_argument("--report-only", action="store_true", help="CPU only, report available videos and cached scores")
    p.add_argument("--skip-judge", action="store_true", help="skip Qwen inference, keep cached scores")
    inference.add_h3_options(p)
    # Match the checkpoint identifier in the published control requests.
    p.set_defaults(steps=200, seed=42, model=os.getenv("H3_MODEL") or "MiniMaxAI/MiniMax-H3")
    args = p.parse_args(argv)
    args.input = args.input.expanduser().resolve()
    args.out = (args.out or args.input.with_name(args.input.name + "_noise")).expanduser().resolve()
    args.h3_baseline_root = args.h3_baseline_root.expanduser().resolve()
    if args.out == args.input or args.input in args.out.parents:
        p.error("Choose a separate --out outside the 0.50 batch")
    if args.ref2va_url or args.steps != 200:
        p.error("This experiment requires local draft initialization and --steps 200")
    args.devices = [d.strip() for d in args.devices.split(",") if d.strip()]
    if args.report_only or args.dry_run:
        return args
    if not args.devices or len(set(args.devices)) != len(args.devices) or len(args.devices) % args.tp:
        p.error("Select distinct --devices with a count divisible by --tp")
    return args


def baseline(args, row):
    """Validate the published 0.50 arm without invalidating it on reporting code changes."""
    folder = args.input / "predicted" / row["split"] / "cases" / row["name"]
    record = read(folder / ".stages/refine.json")
    item, cfg = record["inputs"], record["config"]
    stage = Stage(args.input, folder, "refine", item, cfg, FILES)
    receipt = read(folder / "draft_init.json")
    spec = dict(id=stage.key, path=item["draft"], draft_sha256=item["draft_sha256"], strength=0.5)
    fixed = dict(seed=args.seed, steps=args.steps, strength=0.5, noise_mode="global",
                 pipeline=refine.PIPELINE, sglang=refine.SGLANG_VERSION)
    expected = dict(spec, seed=args.seed, full_steps=args.steps, pipeline=refine.PIPELINE,
                    sglang=refine.SGLANG_VERSION)
    original = copy(args)
    original.model = cfg["model"]
    body = h3.payload(**refine._draft_parameters(original, item, spec))
    if (not stage.hit() or any(cfg.get(k) != v for k, v in fixed.items())
            or any(receipt.get(k) != v for k, v in expected.items())
            or read(folder / "output.request.json") != body
            or item["instruction"] != row["instruction"] or item["case"] != row["name"]
            or not Path(item["source"]).samefile(row["source"])
            or digest(Path(item["source"])) != item["source_sha256"]
            or digest(Path(item["draft"])) != item["draft_sha256"]
            or row["sha256"]["source"] != item["source_sha256"]
            or row["sha256"]["candidate"] != record["sha256"]["output.mp4"]
            or row["sha256"]["target"] != digest(Path(row["target"]))):
        raise ValueError(f"{row['id']}: 0.50 inputs, prompt, output or sampler settings changed")
    return stage


def plan(args, manifest):
    rows = [r for r in manifest["cases"] if "sha256" in r and (not args.case or r["name"] in args.case)]
    unknown = set(args.case or []) - {r["name"] for r in rows}
    if unknown or not rows:
        raise ValueError(f"No scored 0.50 video for {sorted(unknown)}")
    code = refine._code("h3_draft.py", "h3_draft_pipeline/__init__.py", "../bench/h3.py")
    jobs, pending = [], []
    for row in rows:
        orig = baseline(args, row)
        item = orig.record["inputs"]
        arms = {0.5: orig}
        for strength in STRENGTHS[1:]:
            config = dict(orig.record["config"], model=args.model, strength=strength, code=code)
            folder = args.out / f"s{strength:.2f}" / row["id"]
            stage = Stage(args.out, folder, "refine", item, config, FILES)
            if not stage.hit():
                pending.append((stage, item))
            arms[strength] = stage
        jobs.append((row, arms))
    return jobs, pending


def compare(args, row, arms):
    panels = [("Source", Path(row["source"])), ("Target", Path(row["target"]))]
    h3_video = args.h3_baseline_root / row["id"] / "edited.mp4"
    if h3_video.is_file():
        panels.append(("H3 baseline", h3_video))
    panels.append(("Draft", Path(arms[0.5].record["inputs"]["draft"])))
    outputs = [(f"strength {s:.2f}", stage.folder / "output.mp4") for s, stage in arms.items()]
    dest = args.out / "comparisons" / row["id"]
    if len(panels) == 4:
        phycove_media.compare(panels + outputs, dest / "comparison.mp4", columns=3)
    else:
        phycove_media.compare(panels, dest / "references.mp4")
        phycove_media.compare(outputs, dest / "comparison.mp4")


def measure(args, job):
    row, arms = job
    draft = Path(arms[0.5].record["inputs"]["draft"])
    results = []
    for strength, stage in arms.items():
        video = stage.folder / "output.mp4"
        result = dict(id=row["id"], strength=strength, output=str(video), status="pending")
        if strength == 0.5 or stage.hit():
            receipt = read(stage.folder / "draft_init.json")
            result.update(status="ready", video_sigma=receipt["video_sigma"],
                          denoise_steps=receipt["denoise_steps"])
            result.update(metrics.measure(Path(row["source"]), Path(row["target"]), draft, video))
        results.append(result)
    if all(r["status"] == "ready" for r in results):
        compare(args, row, arms)
    return results


def judge_options(args, manifest):
    cfg = manifest["config"]
    opts = score.options(["--input", str(args.out), "--out", str(args.out / "scores"),
                          "--devices", ",".join(args.devices) or "0", "--cf", "none", "--model", cfg["model"]])
    algorithms = {axis: cfg["algorithms"][axis] for axis in ("ea", "pc")}
    if not (args.report_only or args.skip_judge) and (
            cfg["judge"] != "qwen" or score.versions(opts) != algorithms):
        raise ValueError("Qwen model or scoring protocol changed since the 0.50 run")
    return opts, algorithms


def judge(args, manifest, results, opts, algorithms):
    """Use the original EA/PC protocol, loading local Qwen once for all new arms."""
    base = copy(opts)
    base.out = args.input / "scores"
    run_judge = not (args.report_only or args.skip_judge)
    originals = {r["id"]: r for r in manifest["cases"]}
    planned = []
    for result in results:
        if result["status"] != "ready":
            continue
        row = originals[result["id"]]
        if result["strength"] == 0.5:
            for axis in algorithms:
                result[axis] = score.cached(base, row, axis).get("result", {}).get("score")
            continue
        task = {k: row[k] for k in ("split", "name", "edit_type", "category", "onset",
                                    "instruction", "source", "target")}
        task.update(id=f"s{result['strength']:.2f}/{row['id']}", candidate=result["output"])
        planned.append((result, score.plan(opts, task, algorithms)))
    if run_judge:
        score.dispatch(opts, [r for _, r in planned if r.get("pending")])
    for result, row in planned:
        scores = score.collect(opts, row, {})
        result.update(ea=scores["ea"], pc=scores["pc"])
        if run_judge and scores["error"]:
            result["error"] = scores["error"]


def summarize(rows, eligible=None):
    ready = [r for r in rows if r["status"] == "ready"]
    summary = dict(ready=len(ready), pending=len(rows) - len(ready))
    for metric in METRICS:
        values = [r[metric] for r in ready if r.get(metric) is not None
                  and (eligible is None or r["id"] in eligible[metric])]
        summary[metric + "_n"] = len(values)
        summary[metric] = (mean if metric in ("ea", "pc") else median)(values) if values else None
    return summary


def report(args, results):
    groups = {f"{s:.2f}": [r for r in results if r["strength"] == s] for s in STRENGTHS}
    paired = set.intersection(*({r["id"] for r in rows if r["status"] == "ready"} for rows in groups.values()))
    # A static clip or failed judge pass may be missing just one metric.
    eligible = {k: paired - {r["id"] for r in results if r.get(k) is None} for k in METRICS}
    summary = dict(available={s: summarize(rows) for s, rows in groups.items()},
                   paired_cases=len(paired),
                   paired={s: summarize([r for r in rows if r["id"] in paired], eligible)
                           for s, rows in groups.items()})
    fields = ["id", "strength", "status", "video_sigma", "denoise_steps", "source_mae",
              "conflict_source_mae", "source_coverage", "draft_motion", "ea", "pc", "output", "error"]
    save(args.out / "summary.json", summary)
    with TemporaryDirectory(dir=args.out) as tmp:
        target = Path(tmp) / "results.csv"
        with target.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(results)
        target.replace(args.out / target.name)
    print("strength  ready  pending  source_mae  conflict_mae  draft_motion  EA  PC")
    for s, values in summary["available"].items():
        print(s, *(round(v, 4) if isinstance(v, float) else v if v is not None else "-"
                   for k, v in values.items() if not k.endswith("_n")), sep="  ")
    print(f"Matched cases across all strengths: {len(paired)}. Reports: {args.out}")


def run(argv=None):
    args = options(argv)
    manifest = read(args.input / "scores/manifest.json")
    jobs, pending = plan(args, manifest)
    print(f"{len(jobs)} verified 0.50 controls, {len(jobs) * len(STRENGTHS)} total, "
          f"{len(pending)} pending H3 generations. Output: {args.out}", flush=True)
    if args.dry_run:
        return 0
    opts, algorithms = judge_options(args, manifest)
    args.out.mkdir(parents=True, exist_ok=True)
    if pending and not args.report_only:
        refine._generate_from_drafts(args, args.out, pending)
    with ThreadPoolExecutor(max_workers=3) as pool:
        results = [r for group in pool.map(lambda j: measure(args, j), jobs) for r in group]
    try:
        judge(args, manifest, results, opts, algorithms)
    finally:
        report(args, results)
    return int(any(r.get("error") for r in results))


if __name__ == "__main__":
    sys.exit(run())
