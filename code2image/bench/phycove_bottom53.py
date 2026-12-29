"""Run the fixed 53 lowest-scoring H3 edits, then score the new predictions."""

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

from . import phycove_score as score
from ..video_edit import __main__ as edit, dataset, gpt_tasks
from ..video_edit.primitives import MODES
from ..video_edit.cache import digest, read


ROOT = Path(__file__).resolve().parents[2]
SELECTION = ROOT / "examples/phycove_bottom53.csv"


def selection():
    with SELECTION.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    baseline = {}
    groups = {split: [] for split in score.SPLITS}
    for row in rows:
        key = row["id"]
        split, name = key.split("/", 1)
        groups[split].append(name)
        ea, pc = int(row["ea"]), int(row["pc"])
        baseline[key] = dict(ea=ea, pc=pc, joint=int(ea >= 4 and pc >= 4), cf_proxy=float(row["cf_proxy"]))
    if len(baseline) != 53 or len(groups["simulation"]) != 48 or len(groups["real"]) != 5:
        raise ValueError(f"Expected 48 simulation and 5 real cases in {SELECTION}")
    return baseline, groups


def reset_index(inputs, groups):
    # Invalidate both splits up front, even if the next run is interrupted midway.
    for split, names in groups.items():
        folder = inputs / "predicted" / split / "cases"
        folder.mkdir(parents=True, exist_ok=True)
        for name in names:
            link = folder / name / "output.mp4"
            if link.is_symlink():
                link.unlink()
            elif link.exists():
                raise FileExistsError(link)


def stage_events(root, offset):
    """Use only this invocation, even if a previous run left files in the same folder."""
    manifest = root / "manifest.jsonl"
    events = {}
    if manifest.is_file():
        with manifest.open("rb") as f:
            f.seek(offset)
            for line in f:
                event = json.loads(line)
                events[event["subject"], event["stage"]] = event
    return events


def index_outputs(root, inputs, names, events):
    """Only expose videos accepted by refine during this invocation, including cache hits."""
    for name in names:
        event = events.get(("cases/" + name, "refine"))
        if not event or event["status"] not in ("cached", "complete"):
            continue
        folder = root / "cases" / name
        video = folder / "output.mp4"
        receipt = read(folder / ".stages/refine.json")
        if receipt["signature"] != event["signature"] or digest(video) != receipt["sha256"]["output.mp4"]:
            raise ValueError(f"Changed refine output for {video}")
        link = inputs / "cases" / name / "output.mp4"
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(os.path.relpath(video, link.parent))


def focused_rows(root, names, events, goal):
    """Source failures may block several edits. Unstarted jobs stay distinct from failures."""
    rows = []
    for name in names:
        source = "sources/" + name.split("/")[0]
        case = "cases/" + name
        errors = [e for (subject, _), e in events.items()
                  if subject in (source, case, "requests/" + name) and e["status"] in ("failed", "missing")]
        stages = {}
        for stage, subject in (("render", case), ("request", "requests/" + name), ("refine", case)):
            event = events.get((subject, stage), {})
            stages[stage] = event.get("status", "")
        draft = root / "drafts" / (name + ".mp4")
        if stages["render"] in ("complete", "cached") and not draft.is_file():
            stages["render"] = "unpublished"
        done = stages[goal] in ("complete", "cached")
        failure = errors[-1] if errors and not done else {}
        rows.append(dict(id=f"{root.name}/{name}", **stages,
                         status="complete" if done else "failed" if failure else "incomplete",
                         failed_stage=failure.get("stage", ""), reason=failure.get("reason", "")))
    return rows


def focused_report(out, rows, goal, cfg):
    with (out / "generation.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = dict(selected=len(rows), goal=goal, calibrated_presets=cfg.calibrated_presets,
                   noise_strength=cfg.noise_strength, noise_schedule=cfg.noise_schedule)
    for stage in ("render", "request", "refine"):
        summary[stage] = sum(row[stage] in ("complete", "cached") for row in rows)
    for status in ("complete", "failed", "incomplete"):
        summary[status] = sum(row["status"] == status for row in rows)
    score.worker.save(out / "generation_summary.json", summary)
    print("Generation:", json.dumps(summary, indent=2))
    return summary["complete"] == len(rows)


def compare(out, baseline):
    results = {r["id"]: r for r in map(json.loads, (out / "scores.jsonl").read_text().splitlines())}
    if results.keys() != baseline.keys():
        raise ValueError("Scored IDs differ from the 53 selected edits")
    pairs, rows = [], []
    for key, old in baseline.items():
        new = results[key]
        row = dict(id=key, error=new["error"])
        for metric in ("ea", "pc", "joint", "cf_proxy"):
            row["h3_" + metric] = old[metric]
            row["ours_" + metric] = new[metric]
            row["delta_" + metric] = None if new[metric] is None else new[metric] - old[metric]
        if new["joint"] is not None:
            pairs.append(key)
        rows.append(row)
    with (out / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    paired = dict(selected=len(rows), paired=len(pairs))
    for metric in ("ea", "pc", "joint_pct", "cf_proxy"):
        field = "joint" if metric == "joint_pct" else metric
        valid = [k for k in pairs if results[k][field] is not None]
        if not valid:
            continue
        scale = 100 if field == "joint" else 1
        old, new = (scale * sum(source[k][field] for k in valid) / len(valid)
                    for source in (baseline, results))
        paired[metric] = dict(n=len(valid), h3=old, ours=new, delta=new - old)
    score.worker.save(out / "paired_summary.json", paired)
    print("Paired results:", json.dumps(paired, indent=2))


def run(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
        epilog="Other options are passed to run_code2video_editing.sh, e.g. --gpt-api chat. "
               "For focused generation, --worker-mode {auto,resident,isolated} controls model "
               "reuse across scenes (default auto). --scene-workers N limits concurrent "
               "source scenes (default 0 for automatic selection).")
    parser.add_argument("--workflow", choices=("direct", "fitted", "focused"), default="direct")
    parser.add_argument("--asset-mode", choices=MODES, default="sam3d")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--data", type=Path, default=ROOT / "data/PhyCoVE")
    parser.add_argument("--devices", default=os.getenv("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7"))
    parser.add_argument("--gpus-per-worker", type=int, help="GPUs per scoring replica (default 2)")
    parser.add_argument("--score-only", action="store_true", help="retry scoring the latest indexed run")
    parser.add_argument("--dry-run", action="store_true", help="check selection and plan without GPU or API")
    args, extra = parser.parse_known_args(argv)
    default = {"direct": "bottom53_direct", "fitted": "bottom53",
               "focused": "bottom53_focused_full"}[args.workflow]
    if args.asset_mode != "sam3d":
        default += "_" + args.asset_mode
    extra.extend(["--asset-mode", args.asset_mode])
    out = (args.out or ROOT / "outputs/code2video_editing" / default).expanduser().resolve()
    base, groups = selection()
    flags = ["--workflow", args.workflow, "--out", str(out), "--data", str(args.data), "--devices", args.devices,
             "--qwen-devices", ",".join(args.devices.split(",")[:2]), *extra]
    if args.dry_run:
        flags.append("--dry-run")
    # A scoring-only job need not satisfy H3's tensor-parallel GPU count.
    stop = "scene" if args.score_only else "refine"
    cfg = edit.options(["run", "--stop-after", stop, *flags])
    focused = args.workflow == "focused"
    allowed = ("render", "refine") if focused and not args.score_only else (stop,)
    if (cfg.case or cfg.source_video or cfg.reuse_direct_run or cfg.stop_after not in allowed
            or cfg.start_at != "prepare"):
        parser.error("The 53 cases are fixed and run from prepare through refine (or render for focused)")
    goal = "request" if cfg.request_only else cfg.stop_after
    evaluate = args.score_only or goal == "refine"
    inputs = out / "score_inputs"
    scoring = score.options(["--input", str(inputs), "--out", str(out / "scores"),
                             "--data", str(cfg.data), "--devices", args.devices,
                             "--model", str(cfg.qwen_model), "--qwen-python", str(cfg.qwen_python),
                             "--judge", "qwen", "--cf", "proxy",
                             *[f"--case={k.split('/', 1)[1]}" for k in base],
                             *([f"--gpus-per-worker={args.gpus_per_worker}"]
                               if args.gpus_per_worker is not None else [])])
    # Validate both metadata sources before any paid requests.
    tasks = {r["id"]: r for r in score.select(scoring)}
    if tasks.keys() != base.keys():
        raise ValueError("Scoring metadata does not match the fixed selection")
    for task in tasks.values():
        for role in (("source", "target") if evaluate else ("source",)):
            if not Path(task[role]).is_file():
                raise FileNotFoundError(task[role])
    if evaluate:
        score.versions(scoring)
    for split, names in groups.items():
        cases, _ = dataset.select(cfg.data, split, names)
        for case in cases:
            task = tasks[f"{split}/{case.name}"]
            if case.instruction != task["instruction"] or not case.source.samefile(task["source"]):
                raise ValueError(f"Generation and scoring inputs differ for {task['id']}")
        print(f"{split}: {len(cases)} edits, {len({c.scene for c in cases})} sources")
    print(f"Output: {out}")
    if evaluate:
        print(f"Scoring: Qwen EA, PC, Joint, CF_proxy on {len(tasks)} selected edits")
    failed = False
    if args.score_only:
        if not all((inputs / "predicted" / s / "cases").is_dir() for s in groups):
            raise ValueError(f"No indexed run at {inputs}")
        if args.dry_run:
            scoring.dry_run = True
            return score.run(scoring)
    else:
        rows = []
        if not args.dry_run:
            gpt_tasks.make_client(cfg)
            if evaluate:
                reset_index(inputs, groups)
        # One scheduler can reuse perception workers and an H3 session across
        # both splits. Keep distinct manifests, cache keys and scoring paths.
        together = (focused and cfg.worker_mode in ("auto", "resident")
                    and cfg.noise_mode == "global" and not cfg.draft_root)
        batches = {"both": groups} if together else {s: {s: names} for s, names in groups.items()}
        for selection_split, members in batches.items():
            offsets = {}
            cmd = ["bash", "scripts/run_code2video_editing.sh", *flags, "--split", selection_split]
            for split, names in members.items():
                manifest = out / "predicted" / split / "manifest.jsonl"
                offsets[split] = manifest.stat().st_size if manifest.exists() else 0
                prefix = f"{split}/" if together else ""
                cmd.extend(f"--case={prefix}{name}" for name in names)
            result = subprocess.run(cmd, cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=args.devices))
            failed |= result.returncode != 0
            if args.dry_run:
                continue
            for split, names in members.items():
                root = out / "predicted" / split
                events = stage_events(root, offsets[split])
                if evaluate:
                    index_outputs(root, inputs / "predicted" / split, names, events)
                if focused:
                    rows.extend(focused_rows(root, names, events, goal))
        if focused and not args.dry_run:
            out.mkdir(parents=True, exist_ok=True)
            failed |= not focused_report(out, rows, goal, cfg)
    if args.dry_run or not evaluate:
        return int(failed)
    # Missing candidates stay in the report as failures. Never substitute a baseline clip.
    status = score.run(scoring)
    compare(scoring.out, base)
    return int(failed or status)


if __name__ == "__main__":
    try:
        sys.exit(run())
    except (OSError, ValueError, KeyError) as exc:
        sys.exit(f"bottom53: {exc}")
