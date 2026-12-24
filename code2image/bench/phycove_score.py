"""Score existing PhyCoVE edits. Local by default, no H3 model or regeneration."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from fractions import Fraction
from io import StringIO
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from uuid import uuid4

from .. import gpt, runtime
from ..video_edit.cache import digest, read, signature
from . import phycove_score_worker as worker
from .inference import positive


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
QWEN = ROOT.parents[1] / "reward_model/VideoReward/checkpoints/Qwen/Qwen3.8-27B"
SPLITS = ("simulation", "real")


def options(argv=None):
    p = argparse.ArgumentParser(prog="bash scripts/score_h3_phycove.sh", description=__doc__)
    p.add_argument("--input", type=Path, default=ROOT / "outputs/h3_phycove")
    p.add_argument("--data", type=Path, default=ROOT / "data/PhyCoVE")
    p.add_argument("--repo", type=Path, default=os.getenv("PHYCOVE_REPO", ROOT.parent / "PhyCoVE"),
                   help="PhyCoVE code checkout with eval/judge and eval/metrics")
    p.add_argument("--out", type=Path, help="default: sibling <input>_scores")
    p.add_argument("--subset", choices=("all", *SPLITS), default="all")
    p.add_argument("--case", action="append", help="scene/case_id, repeatable")
    p.add_argument("--limit", type=positive)
    p.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--dry-run", action="store_true", help="inventory and cache plan only")
    p.add_argument("--judge", choices=("qwen", "openai", "none"), default="qwen",
                   help="EA/PC judge. Only openai sends frames to an external API")
    p.add_argument("--model", help="local Qwen directory or Responses API model ID")
    p.add_argument("--effort", default=os.environ.get("PHYCOVE_JUDGE_EFFORT", "medium"))
    p.add_argument("--qwen-python", default=os.environ.get("VLM_PYTHON", str(ROOT / ".venv-qwen-image/bin/python")))
    p.add_argument("--devices", default=os.environ.get("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7"))
    p.add_argument("--gpus-per-worker", type=positive, help="default: two GPUs per Qwen copy, one if only one visible")
    p.add_argument("--retries", type=int, default=1, help="extra judge attempts per axis")
    p.add_argument("--cf", choices=("proxy", "auto", "rescore", "existing", "none"), default="proxy",
                   help="proxy: local grid measurements. auto: upstream SAM2 + CoTracker3. "
                        "rescore: repeat upstream scoring. existing: load the matching CF workspace")
    p.add_argument("--cf-work", type=Path, help="dedicated upstream tracking workspace (default <out>/cf_work)")
    args = p.parse_args(argv)
    for key in ("input", "data", "repo"):
        setattr(args, key, getattr(args, key).expanduser().resolve())
    args.out = (args.out or args.input.with_name(args.input.name + "_scores")).expanduser().resolve()
    args.cf_work = (args.cf_work or args.out / "cf_work").expanduser().resolve()
    if args.judge == "none" and args.cf == "none":
        p.error("select a judge or a CF mode")
    if args.judge == "qwen":
        args.model = str(Path(args.model or os.environ.get("VLM_MODEL") or QWEN).expanduser().resolve())
    elif args.judge == "openai":
        args.model = args.model or os.environ.get("PHYCOVE_JUDGE_MODEL", "gpt-6-astra")
    if args.retries < 0:
        p.error("--retries must be nonnegative")
    args.devices = [v.strip() for v in args.devices.split(",") if v.strip()]
    if (args.judge == "qwen" or args.cf == "auto") and (
            not args.devices or len(set(args.devices)) != len(args.devices)):
        p.error("select distinct GPUs with --devices")
    args.gpus_per_worker = args.gpus_per_worker or min(len(args.devices), 2)
    if args.judge == "qwen" and len(args.devices) % args.gpus_per_worker:
        p.error("--gpus-per-worker must divide the number of GPUs")
    if args.cf in ("auto", "rescore") and (args.case or args.limit or args.subset != "all"):
        p.error("upstream tracking and rescoring require the full benchmark. Use --cf proxy or existing for subsets")
    return args


def select(args):
    selected = set(args.case or [])
    rows, seen = [], set()
    for split in SPLITS:
        if args.subset not in ("all", split):
            continue
        data = args.data if split == "simulation" else args.data / "real"
        refined_root = args.input / "predicted" / split / "cases"
        use_refined = refined_root.is_dir()
        for line in (data / "metadata.jsonl").read_text("utf-8").splitlines():
            meta = json.loads(line)
            name = meta["id"]
            if selected and name not in selected:
                continue
            key = f"{split}/{name}"
            if (not re.fullmatch(r"[\w-]+/[\w-]+", name) or key in seen
                    or name != f"{meta['scene']}/{meta['case_id']}"):
                raise ValueError(f"Invalid or duplicate PhyCoVE ID: {key}")
            seen.add(key)
            onset = meta["applies_from_frame"] - 1
            instruction = meta["prompt_quantitative_en"].strip()
            if (not instruction or Fraction(meta["fps"]) != 24 or meta["frames"] != 96
                    or not 0 <= onset < 96 or abs(onset / 24 - meta["application_time_sec"]) > 1e-4):
                raise ValueError(f"Unexpected PhyCoVE metadata for {key}")
            # Use the release for both references. A comparison MP4 contains GT
            # pixels and must never be taken as the model prediction.
            baseline = args.input / key / "edited.mp4"
            candidate = refined_root / name / "output.mp4" if use_refined else baseline
            op = meta["edit_dsl"].split()[0]
            rows.append(dict(id=key, split=split, name=name, category=meta["interaction_category"],
                             edit_type={"ADD": "Add", "DELETE": "Remove"}.get(op, "Modify"),
                             instruction=instruction, onset=onset,
                             source=str(data / meta["source_file_name"]), target=str(data / meta["file_name"]),
                             candidate=str(candidate)))
    unknown = selected - {r["name"] for r in rows}
    if unknown or not rows:
        raise ValueError(f"No matching PhyCoVE task(s): {sorted(unknown)}")
    return rows[:args.limit]


def versions(args):
    common = [digest(HERE / f) for f in ("phycove_score.py", "phycove_score_worker.py")]
    versions = {}
    if args.cf == "proxy":
        versions["cf_proxy"] = signature([common, digest(HERE / "phycove_cf_proxy.py")])
    if args.judge != "none":
        prompts = [digest(args.repo / "eval/judge" / f) for f in ("evaluate.py", "full_frame_pc.py")]
        if args.judge == "qwen":
            identity = [(f.name, f.stat().st_size, f.stat().st_mtime_ns)
                        for f in sorted(Path(args.model).glob("*")) if f.is_file()]
        else:
            identity = [gpt._base_url(None), args.effort]
        judge = signature([common, prompts, args.judge, args.model, identity,
                           digest(HERE / "phycove_score_judge.py"), digest(HERE.parent / "vlm_worker.py")])
        versions.update(pc=judge, ea=judge)
    return versions


def cached(args, row, axis):
    path = args.out / "cases" / row["id"] / (axis + ".json")
    try:
        record = read(path)
        if (record["signature"] == row["keys"][axis] and record["axis"] == axis
                and record["id"] == row["id"]):
            return record
    except (OSError, ValueError, TypeError, KeyError):
        pass
    return {}


def plan(args, row, algorithms):
    try:
        hashes = {}
        for role in ("source", "target", "candidate"):
            path = Path(row[role])
            if not path.is_file() or not path.stat().st_size:
                raise FileNotFoundError(f"Missing or empty {role}: {path}")
            hashes[role] = digest(path)
        row["sha256"] = hashes
    except OSError as e:
        row["error"] = str(e)
        return row
    base = signature(row)
    row["keys"] = {axis: signature([base, axis, version]) for axis, version in algorithms.items()}
    row["pending"] = [axis for axis in algorithms
                      if not args.resume or "result" not in cached(args, row, axis)]
    if row["pending"]:
        row["attempt"] = uuid4().hex
    return row


def dispatch(args, pending):
    if not pending:
        return
    import imageio_ffmpeg

    if args.judge != "none":
        from .phycove_score_judge import _protocol
        _protocol(args.repo)
    job = dict(judge=args.judge, model=args.model, effort=args.effort, repo=str(args.repo),
               out=str(args.out), ffmpeg=imageio_ffmpeg.get_ffmpeg_exe(), retries=args.retries)
    needs_model = any(set(row["pending"]) & {"pc", "ea"} for row in pending)
    if not needs_model or args.judge != "qwen":
        if needs_model:
            gpt._api_key()
            print("OpenAI judge selected. Sending frame sheets to the configured API.", flush=True)
        worker.run(dict(job, items=pending, group=args.judge if needs_model else "CPU"))
        return
    if not Path(args.model).is_dir():
        raise FileNotFoundError(f"Set --model to a local Qwen checkpoint. Missing {args.model}")
    width = args.gpus_per_worker
    groups = [",".join(args.devices[i:i+width]) for i in range(0, len(args.devices), width)]
    groups = groups[:len(pending)]

    def launch(index):
        devices = groups[index]
        shard = dict(job, group="GPU " + devices, items=pending[index::len(groups)])
        runtime.run_worker(args.qwen_python, "bench.phycove_score_worker", shard, devices)

    print(f"Loading {len(groups)} Qwen replicas on {groups}", flush=True)
    with ThreadPoolExecutor(max_workers=len(groups)) as pool:
        list(pool.map(launch, range(len(groups))))


def track_scores(args, rows):
    """Keep the upstream file layout and caches isolated from generated videos."""
    if args.cf in ("none", "proxy"):
        return {}
    work = args.cf_work
    manifest = work / "inputs.json"
    predicted = work / "predictions"
    roots = {split: predicted / split for split in SPLITS}
    if args.cf == "auto":
        if len(rows) != 533 or any("error" in r for r in rows):
            raise ValueError("CF tracking requires all 533 videos. Check manifest.json or use --cf proxy")
        work.mkdir(parents=True, exist_ok=True)
        if not manifest.exists():
            if any(work.iterdir()):
                raise ValueError("Choose an empty --cf-work for a new set of predictions")
            worker.save(manifest, {r["id"]: r["sha256"] for r in rows})
    if not manifest.is_file():
        raise ValueError(f"No matching tracking run in {work}. Run --cf auto first")
    recorded = read(manifest)
    for r in rows:
        if recorded.get(r["id"]) != r.get("sha256"):
            raise ValueError(f"Changed tracking input {r['id']}. Use a new --cf-work")
        if args.cf == "existing":
            continue
        dest = roots[r["split"]] / "minimax_h3/videos" / (r["name"] + ".mp4")
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.is_symlink() or dest.exists():
            if dest.resolve() != Path(r["candidate"]).resolve():
                raise ValueError(f"Conflicting prediction link {dest}")
        else:
            dest.symlink_to(Path(r["candidate"]).resolve())
    if args.cf != "existing":
        env = runtime.worker_environment(os.getenv("CF_PYTHON", "python3"), ",".join(args.devices))
        env.update(PHYCOVE_ROOT=str(args.data), PHYCOVE_REPO=str(args.repo), WORK=str(work),
                   PRED_ROOT=str(roots["simulation"]), PRED_ROOT_REAL=str(roots["real"]))
        subprocess.run(["bash", str(ROOT / "scripts/run_phycove_cf.sh"), args.cf],
                       cwd=ROOT, env=env, check=True)
    scores = {}
    for split, prefix in (("simulation", "sim"), ("real", "real")):
        if not any(r["split"] == split for r in rows):
            continue
        for entry in read(work / f"cf_{prefix}_final.json"):
            subset, scene, case = entry["name"].split("__")
            key = f"{split}/{scene}/{case}"
            if subset != prefix or key in scores:
                raise ValueError(f"Unexpected CF record {key}")
            item = entry.get("s", {}).get("minimax_h3") or {}
            value = item.get("kq") if entry.get("valid") else None
            if value is not None and (not math.isfinite(value) or not -1 <= value <= 1):
                raise ValueError(f"Invalid CF for {key}: {value}")
            reason = None if value is not None else (
                "no_scorable_prediction_track" if entry.get("valid") else "no_valid_reference_quantity")
            scores[key] = dict(cf=value, cf_quantities=item.get("nkey"), cf_reason=reason)
    return scores


def collect(args, row, tracked):
    result = {k: row[k] for k in ("id", "split", "edit_type", "category", "onset", "candidate")}
    result.update(ea=None, pc=None, joint=None, cf_proxy=None, cf=None, cf_quantities=None, cf_reason=None)
    errors = [row["error"]] if "error" in row else []
    for axis in row.get("keys", {}):
        record = cached(args, row, axis)
        if axis in row["pending"] and record.get("attempt") != row["attempt"]:
            record = {}
        if "result" not in record:
            errors.append(axis + ": " + record.get("error", "missing worker result"))
        elif axis == "cf_proxy":
            result["cf_proxy"] = record["result"]["cf_proxy"]
            result["cf_reason"] = record["result"].get("reason")
        else:
            result[axis] = record["result"]["score"]
    if args.cf in ("auto", "rescore", "existing"):
        result.update(tracked.get(row["id"], {"cf_reason": "no_tracking_record"}))
    if result["ea"] is not None and result["pc"] is not None:
        result["joint"] = int(result["ea"] >= 4 and result["pc"] >= 4)
    result["error"] = " | ".join(errors)
    return result


def summarize(rows):
    result = {"cases": len(rows), "failed": sum(bool(r["error"]) for r in rows)}
    for axis in ("ea", "pc", "joint", "cf", "cf_proxy"):
        values = [r[axis] for r in rows if r[axis] is not None]
        result[axis + "_n"] = len(values)
        mean = sum(values) / len(values) if values else None
        if axis == "joint":
            result["joint_pct"] = 100 * mean if mean is not None else None
        else:
            result[axis] = mean
    return result


def report(args, rows, tracked, config, failure):
    scores = [collect(args, r, tracked) for r in rows]
    summary = dict(config=config, overall=summarize(scores), run_error=failure)
    for key in ("split", "edit_type", "category"):
        summary["by_" + key] = {k: summarize([r for r in scores if r[key] == k])
                                for k in sorted({r[key] for r in scores})}
    csv_text = StringIO()
    writer = csv.DictWriter(csv_text, fieldnames=list(scores[0]))
    writer.writeheader()
    writer.writerows(scores)
    with TemporaryDirectory(dir=args.out) as tmp:
        for name, content in (("scores.csv", csv_text.getvalue()),
                              ("scores.jsonl", "".join(json.dumps(r, ensure_ascii=False, allow_nan=False)
                                                      + "\n" for r in scores))):
            file = Path(tmp) / name
            file.write_text(content, encoding="utf-8")
            file.replace(args.out / name)
    worker.save(args.out / "summary.json", summary)
    print(f"Overall: {json.dumps(summary['overall'])}\nResults: {args.out}", flush=True)
    for r in [s for s in scores if s["error"]][:5]:
        print(f"{r['id']}: {r['error']}", file=sys.stderr)
    return summary["overall"]


def run(args):
    tasks = select(args)
    algorithms = versions(args)
    print(f"Selected {len(tasks)} PhyCoVE videos. Judge={args.judge}, CF={args.cf}. "
          "Checking input hashes and saved scores...", flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        rows = list(pool.map(lambda row: plan(args, row, algorithms), tasks))
    pending = [r for r in rows if r.get("pending")]
    errors = [r for r in rows if "error" in r]
    print(f"Missing inputs: {len(errors)}. Pending: "
          f"{dict(Counter(axis for r in pending for axis in r['pending']))}", flush=True)
    if args.dry_run:
        for row in errors[:5]:
            print(row["error"], file=sys.stderr)
        return int(bool(errors))
    args.out.mkdir(parents=True, exist_ok=True)
    config = dict(input=str(args.input), data=str(args.data), repo=str(args.repo),
                  judge=args.judge, model=args.model, cf_mode=args.cf, algorithms=algorithms,
                  prompt="quantitative_en", fps=24, frames=96, onset_index_base=0,
                  joint="percentage with EA >= 4 and PC >= 4 among complete pairs",
                  cf_work=str(args.cf_work) if args.cf in ("auto", "rescore", "existing") else None,
                  track_review="not verified by this runner", cf_proxy="local grid proxy only")
    worker.save(args.out / "manifest.json", dict(config=config, cases=rows))
    failure, tracked = None, {}
    try:
        tracked = track_scores(args, rows)
        dispatch(args, pending)
    except Exception as exc:
        failure = str(exc)
        print(f"Scoring failed: {failure}", file=sys.stderr)
    overall = report(args, rows, tracked, config, failure)
    if args.cf in ("auto", "rescore", "existing") and not overall["cf_n"]:
        print("No usable CF tracks. Inspect the tracking workspace.", file=sys.stderr)
        return 1
    return int(bool(failure or overall["failed"]))


def main():
    try:
        return run(options())
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        print(f"PhyCoVE: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
