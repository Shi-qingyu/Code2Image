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


def index_outputs(root, inputs, names, offset):
    """Only expose videos accepted by refine during this invocation, including cache hits."""
    manifest = root / "manifest.jsonl"
    accepted = {}
    if manifest.is_file():
        with manifest.open("rb") as f:
            f.seek(offset)
            for line in f:
                event = json.loads(line)
                if event["stage"] == "refine":
                    accepted[event["subject"]] = event
    for name in names:
        event = accepted.get("cases/" + name)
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
        epilog="Other options are passed to run_code2video_editing.sh, e.g. --gpt-api chat.")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/code2video_editing/bottom53")
    parser.add_argument("--data", type=Path, default=ROOT / "data/PhyCoVE")
    parser.add_argument("--devices", default=os.getenv("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7"))
    parser.add_argument("--gpus-per-worker", type=int, help="GPUs per scoring replica (default 2)")
    parser.add_argument("--score-only", action="store_true", help="retry scoring the latest indexed run")
    parser.add_argument("--dry-run", action="store_true", help="check selection and plan without GPU or API")
    args, extra = parser.parse_known_args(argv)
    out = args.out.expanduser().resolve()
    base, groups = selection()
    flags = ["--out", str(out), "--data", str(args.data), "--devices", args.devices,
             "--qwen-devices", ",".join(args.devices.split(",")[:2]), *extra]
    if args.dry_run:
        flags.append("--dry-run")
    # A scoring-only job need not satisfy H3's tensor-parallel GPU count.
    stop = "scene" if args.score_only else "refine"
    cfg = edit.options(["run", "--stop-after", stop, *flags])
    if cfg.case or cfg.stop_after != stop or cfg.start_at != "prepare":
        parser.error("The 53 cases and full prepare → refine range are fixed")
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
        for role in ("source", "target"):
            if not Path(task[role]).is_file():
                raise FileNotFoundError(task[role])
    score.versions(scoring)
    for split, names in groups.items():
        cases, _ = dataset.select(cfg.data, split, names)
        for case in cases:
            task = tasks[f"{split}/{case.name}"]
            if case.instruction != task["instruction"] or not case.source.samefile(task["source"]):
                raise ValueError(f"Generation and scoring inputs differ for {task['id']}")
        print(f"{split}: {len(cases)} edits, {len({c.scene for c in cases})} sources")
    print(f"Output: {out}\nScoring: Qwen EA, PC, Joint, CF_proxy on {len(tasks)} selected edits")
    failed = False
    if args.score_only:
        if not all((inputs / "predicted" / s / "cases").is_dir() for s in groups):
            raise ValueError(f"No indexed run at {inputs}")
        if args.dry_run:
            scoring.dry_run = True
            return score.run(scoring)
    else:
        if not args.dry_run:
            gpt_tasks.make_client(cfg)
            reset_index(inputs, groups)
        for split, names in groups.items():
            root = out / "predicted" / split
            index = inputs / "predicted" / split
            manifest = root / "manifest.jsonl"
            offset = manifest.stat().st_size if manifest.exists() else 0
            cmd = ["bash", "scripts/run_code2video_editing.sh", *flags, "--split", split,
                   *[f"--case={name}" for name in names]]
            result = subprocess.run(cmd, cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=args.devices))
            failed |= result.returncode != 0
            if not args.dry_run:
                index_outputs(root, index, names, offset)
    if args.dry_run:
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
