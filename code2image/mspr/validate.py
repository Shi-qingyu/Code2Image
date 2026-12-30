"""Source-only MSPR evaluation. Fresh perception, online planning and rendering per edit."""

import argparse
import csv
import fcntl
import json
import os
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from queue import Queue

from ..bench.phycove_media import check_clip, compare
from ..runtime import write_json
from ..video_edit import dataset, gpt_tasks
from ..video_edit.cache import digest, read, signature
from . import diagnostics, perception, planner
from .review import archive, page
from .simulation import removal_frames

ROOT = perception.ROOT
SELECTION = ROOT / "examples/phycove_bottom53.csv"
SETTINGS = (
    "qwen_model", "qwen_python", "sam3_model", "sam3_python", "sam3d_repo",
    "sam3d_config", "sam3d_python", "seed", "width", "max_corrections",
    "gpt_model", "gpt_effort", "gpt_api",
)
STATUSES = ("pending", "checks_passed", "unverified", "fallback", "failed", "interrupted")
EVIDENCE = (
    "source/attempts/ground/000.json", "source/grounding.json", "source/tracks.json",
    "source/scene_assets.json", "source.jpg", "trace.json", "model.json",
    "simulation.json", "draft.mp4", "comparison.mp4", "model_io/info.json", "model_io/index.html",
)


def options(argv=None):
    p = argparse.ArgumentParser(prog="bash scripts/run_mspr_validation.sh",
                                description=__doc__, allow_abbrev=False)
    inputs = p.add_mutually_exclusive_group()
    inputs.add_argument("--case", action="append", help="split/scene/edit, repeatable. Default: bottom53")
    inputs.add_argument("--source-video", type=Path, help="A custom source clip instead of PhyCoVE")
    p.add_argument("--instruction", help="Use with --source-video only")
    p.add_argument("--data", type=Path, default=ROOT / "data/PhyCoVE")
    p.add_argument("--out", type=Path)
    p.add_argument("--resume", action="store_true", help="Continue unstarted edits of an identical run")
    p.add_argument("--dry-run", action="store_true", help="Print the frozen selection without inference or writes")
    p.add_argument("--devices", default=os.getenv("CUDA_VISIBLE_DEVICES", "0,1"))
    p.add_argument("--gpus-per-worker", type=int)
    p.add_argument("--max-corrections", type=int, choices=range(4), default=3)
    p.add_argument("--gpt-model", default=os.getenv("GPT_MODEL"))
    p.add_argument("--gpt-effort", default="medium")
    p.add_argument("--gpt-api", choices=["responses", "chat"], default="responses")
    p.add_argument("--gpt-base-url", default=os.getenv("OPENAI_BASE_URL"))
    perception.add_arguments(p, device_flags=False)
    args = p.parse_args(argv)
    if (args.source_video is None) != (args.instruction is None):
        p.error("--source-video and --instruction must be used together")
    if args.width <= 0 or args.width % 32:
        p.error("--width must be a positive multiple of 32")
    devices = [d.strip() for d in args.devices.split(",")]
    count = args.gpus_per_worker if args.gpus_per_worker is not None else min(2, len(devices))
    if (not all(devices) or len(set(devices)) != len(devices) or count < 1
            or len(devices) % count):
        p.error("Use distinct devices and an equal number of GPUs per worker")
    args.groups = [",".join(devices[i:i+count]) for i in range(0, len(devices), count)]
    return args


def select(args):
    if args.source_video:
        case, = dataset.custom(args.source_video.resolve(), [args.instruction])
        return {"custom/" + case.name: case}
    ids = args.case
    if not ids:
        with SELECTION.open(encoding="utf-8-sig", newline="") as stream:
            ids = [row["id"] for row in csv.DictReader(stream)]
        splits = Counter(k.split("/", 1)[0] for k in ids)
        if splits != {"simulation": 48, "real": 5}:
            raise ValueError("Expected 48 simulation and 5 real edits")
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate case ID")
    by_split = {}
    for key in ids:
        split, name = key.split("/", 1)
        by_split.setdefault(split, []).append(name)
    cases = {}
    for split, names in by_split.items():
        # dataset.select follows only the sources table and quantitative English instruction.
        selected, _ = dataset.select(args.data.resolve(), split, names)
        cases.update({split + "/" + case.name: case for case in selected})
    return {key: cases[key] for key in ids}


def protocol(args, cases):
    # Only scheduler-side fingerprints, never additional planner inputs.
    sources = {}
    inputs = []
    for key, case in cases.items():
        if case.source not in sources:
            sources[case.source] = digest(case.source) if case.source.is_file() else None
        inputs.append(dict(id=key, video_sha256=sources[case.source], instruction=case.instruction))
    package = ROOT / "code2image"
    files = list((package / "mspr").rglob("*.py"))
    files += [ROOT / "scripts/run_mspr_validation.sh"]
    files += [package / name for name in (
        "video_edit/planning.py", "video_edit/tracking.py", "video_edit/assets.py",
        "video_edit/evidence.py", "genesis_reconstruction.py", "focused_plate.py",
        "video_edit/gpt_tasks.py", "video_edit/dataset.py", "bench/phycove_media.py",
        "sam3d_backend.py", "vlm_worker.py", "gpt.py", "runtime.py", "splat.py",
        "segmentation.py", "video.py", "geometry.py",
    )]
    settings = {k: str(getattr(args, k)) for k in SETTINGS if getattr(args, k) is not None}
    return dict(inputs=inputs, settings=settings, groups=args.groups,
                endpoint=signature(args.gpt_base_url), qwen_prompt=signature(perception.GROUND),
                gpt_prompt=signature(planner.SYSTEM), source_colors=True, render=True, save_model_io=True,
                code={str(p.relative_to(ROOT)): digest(p) for p in sorted(files)})


def check_inputs(cfg, key, case):
    """A new worker imports the files on disk. Reject mid-run changes."""
    item = next(item for item in cfg["inputs"] if item["id"] == key)
    if item["instruction"] != case.instruction or digest(case.source) != item["video_sha256"]:
        raise ValueError("Input differs from the run protocol")
    for name, expected in cfg["code"].items():
        if digest(ROOT / name) != expected:
            raise ValueError(f"Source changed during validation: {name}")


def command(case, folder, settings, group):
    # Allow-list all worker arguments. No case presets, proposal files or cached sources.
    device = group.split(",")[0]
    cmd = [sys.executable, "-u", "-m", "code2image.mspr", "--render", "--source-colors", "--save-model-io",
           f"--source-video={case.source}", f"--instruction={case.instruction}", f"--out={folder}",
           f"--qwen-devices={group}", f"--sam3-devices={device}", f"--sam3d-device={device}"]
    cmd.extend(f"--{k.replace('_', '-')}={settings[k]}" for k in SETTINGS if k in settings)
    return cmd


def usage(trace):
    calls = trace["gpt_calls"]
    return dict(corrections=trace["corrections"], selected_round=trace["selected_round"],
                gpt_calls=len(calls), tool_turns=sum(c["kind"] == "tools" for c in calls),
                request_errors=sum(c["kind"] == "request_error" for c in calls),
                no_candidate_response=not any(c["kind"] == "candidate" for c in calls))


def audit(folder, instruction, budget):
    """Check provenance and budget independently of the child's exit status."""
    source = folder / "source"
    grounding = read(source / "grounding.json")
    attempts = sorted((source / "attempts/ground").glob("*.json"))
    receipt = read(attempts[0]) if len(attempts) == 1 else {}
    if (grounding.get("instruction") != instruction or not grounding.get("objects")
            or not receipt.get("selected")):
        raise ValueError("Missing fresh instruction-conditioned Qwen grounding")
    _, replayed, changes = perception.parse_grounding(receipt["output"], receipt["indices"])
    if dict(replayed, instruction=instruction) != grounding or changes != receipt["normalization"]:
        raise ValueError("Grounding differs from the recorded Qwen output")
    trace, model, sim = (read(folder / f"{name}.json") for name in ("trace", "model", "simulation"))
    trials = trace["attempts"]
    calls = trace["gpt_calls"]
    tools = [c for c in calls if c["kind"] == "tools"]
    rounds = [c["round"] for c in calls if c["kind"] != "tools"]
    if (trace["planner"] != "Planner" or trace["instruction"] != instruction
            or trace["max_corrections"] != budget or not 1 <= len(trials) <= budget + 1
            or any(c["kind"] not in {"candidate", "tools", "request_error"} for c in calls)
            or rounds != list(range(len(trials))) or rounds != [t["round"] for t in trials]
            or len(tools) > 2 or calls[:len(tools)] != tools or any(c["round"] != 0 for c in tools)
            or sim["corrections"] != len(trials)-1 or trace["corrections"] != len(trials)-1):
        raise ValueError("Invalid GPT provenance or correction budget")
    index = trace["selected_round"]
    if trace["fallback"]:
        if index is not None or any(t["executable"] for t in trials):
            raise ValueError("Inconsistent fallback")
        expected = "fallback"
    else:
        if type(index) is not int or not 0 <= index < len(trials) or not trials[index]["executable"]:
            raise ValueError("No selected executable trial")
        candidate = trials[index]["proposal"]
        if "object_id" in candidate:
            candidate = {"objects": [candidate]}
        if model != candidate:
            raise ValueError("Final model differs from selected GPT proposal")
        expected = "unverified" if sim["issues"] else "checks_passed"
    removed = removal_frames(model)
    ids = {o["object_id"] for o in model["objects"]}
    drawn = sim["render"]["frames_with_assets"]
    # Pure mask removals do not submit splats. All other plans have at least
    # one non-attached proxy, which the renderer must draw for the whole clip.
    if (sim["selected_round"] != index or sim["status"] != expected
            or not ids or set(sim["bindings"]) != ids
            or sim["render"].get("removed_from_frame", {}) != removed
            or {k: v["remove_frame"] for k, v in sim["bindings"].items() if "remove_frame" in v} != removed
            or drawn != (0 if ids == removed.keys() else sim["frames"])):
        raise ValueError("Inconsistent final simulation or render report")
    video = check_clip(folder / "draft.mp4")
    if (video["frames"], video["fps"]) != (sim["frames"], sim["fps"]):
        raise ValueError("Draft timing differs from simulation")
    return dict(status=expected, **usage(trace), removal_count=len(removed),
                grounding_normalizations=len(changes),
                grounded=len(grounding["objects"]), frames=video["frames"], **diagnostics.metrics(folder))


def save(path, data):
    temp = path.with_suffix(".tmp")
    write_json(temp, data)
    temp.replace(path)


def _failure_stage(log):
    stage = "launch"
    with log.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            if line.startswith("[mspr] "):
                stage = line.strip().split()[-1]
    return stage


def execute(out, key, case, cfg, group, base_url):
    record = out / "records" / key
    folder = out / "cases" / key
    record.mkdir(parents=True, exist_ok=False)
    log = record / "worker.log"
    start = time.monotonic()
    row = dict(id=key, status="failed", devices=group, rendered=False, failed_stage="", error="")
    hashes = {}
    stage = "input"
    try:
        check_inputs(cfg, key, case)
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = group
        if base_url:
            env["OPENAI_BASE_URL"] = base_url
        stage = "launch"
        with log.open("w", encoding="utf-8") as stream:
            result = subprocess.run(command(case, folder, cfg["settings"], group),
                                    cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
        if result.returncode:
            stage = _failure_stage(log)
            detail = f"Worker exited with {result.returncode}"
            receipt = folder / "source/attempts/ground/000.json"
            if stage == "qwen" and receipt.is_file():
                detail = read(receipt).get("error") or detail
            raise RuntimeError(f"{detail}. See {log.relative_to(out)}")
        stage = "audit"
        check_inputs(cfg, key, case)
        row.update(audit(folder, case.instruction, int(cfg["settings"]["max_corrections"])))
        row.update(rendered=True, draft=str((folder / "draft.mp4").relative_to(out)))
        stage = "model_io"
        archive.verify_calls(folder)
        stage = "comparison"
        video = folder / "comparison.mp4"
        compare([("Source", case.source), ("MSPR draft", folder / "draft.mp4")], video)
        row["comparison"] = str(video.relative_to(out))
    except Exception as exc:
        row.update(status="failed", failed_stage=stage, error=f"{type(exc).__name__}: {exc}"[:500])
        if (folder / "trace.json").is_file():
            try:
                row.update(usage(read(folder / "trace.json")))
            except (OSError, ValueError, TypeError, KeyError):
                pass  # Preserve the original error even if the trace was interrupted.
    try:
        stage = "model_io"
        index = archive.assemble(folder, folder / "model_io", case.instruction,
                                 row["status"], failed_stage=row["failed_stage"])
        row["review"] = str(index.relative_to(out))
        if row["status"] != "failed":
            stage = "receipt"
            hashes = {name: digest(folder / name) for name in EVIDENCE}
    except Exception as exc:
        row["review_error"] = f"{type(exc).__name__}: {exc}"[:500]
        if row["status"] != "failed":
            row.update(status="failed", failed_stage=stage, error=row["review_error"])
    row["seconds"] = round(time.monotonic() - start, 2)
    save(record / "result.json", dict(row=row, hashes=hashes))
    return row


def resume_row(out, key):
    record = out / "records" / key
    folder = out / "cases" / key
    if not record.exists() and not folder.exists():
        return None
    receipt = record / "result.json"
    if not receipt.exists():
        # An interrupted request may have reached the model. Never reset its budget.
        return dict(id=key, status="interrupted", rendered=False, failed_stage="interrupted")
    result = read(receipt)
    row = result["row"]
    hashes = result["hashes"]
    if (row["id"] != key or row["status"] not in {"checks_passed", "unverified", "fallback", "failed"}
            or (row["status"] != "failed" and set(hashes) != set(EVIDENCE))
            or any(name not in EVIDENCE or digest(folder / name) != value for name, value in hashes.items())):
        raise ValueError(f"Results changed for {key}. Use a new output directory.")
    return row


def report(out, rows):
    records = list(rows.values())
    counts = Counter(r["status"] for r in records)
    summary = {k: counts[k] for k in STATUSES}
    summary.update(selected=len(records), rendered=sum(bool(r.get("rendered")) for r in records),
                   first_pass=sum(bool(r.get("first_pass")) for r in records),
                   passed_after_correction=sum(r["status"] == "checks_passed" and not r["first_pass"]
                                               for r in records),
                   fixed_only=sum(r.get("dof") == 0 for r in records),
                   with_removals=sum(bool(r.get("removal_count")) for r in records),
                   normalized_groundings=sum(bool(r.get("grounding_normalizations")) for r in records),
                   no_motion=sum(bool(r.get("no_motion")) for r in records),
                   no_candidate_response=sum(bool(r.get("no_candidate_response")) for r in records),
                   request_errors=sum(r.get("request_errors", 0) for r in records),
                   failed_stages=dict(Counter(r["failed_stage"] for r in records if r.get("failed_stage"))),
                   semantic_correctness="not_certified")
    temp = out / "results.tmp"
    with temp.open("w", encoding="utf-8-sig", newline="") as stream:
        fields = list(dict.fromkeys(k for row in records for k in row))
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    temp.replace(out / "results.csv")
    save(out / "summary.json", summary)
    page.write_batch_index(out)
    return summary


def run(argv=None):
    args = options(argv)
    cases = select(args)
    cfg = protocol(args, cases)
    run_id = "subset_" + signature(list(cases))[:12] if args.case or args.source_video else "bottom53"
    out = (args.out or ROOT / "outputs/code2video_editing/mspr_validation" / f"{run_id}_v3").resolve()
    if args.dry_run:
        print(json.dumps(dict(out=str(out), **cfg), ensure_ascii=False, indent=2))
        return 0
    if args.resume and not out.is_dir():
        raise ValueError("No run to resume")
    out.mkdir(parents=True, exist_ok=True)
    # Keep two launchers from racing on the same receipts or correction budget.
    with (out / ".validation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return schedule(args, cases, cfg, out)


def schedule(args, cases, cfg, out):
    manifest = out / "protocol.json"
    if args.resume:
        if not manifest.is_file() or read(manifest) != cfg:
            raise ValueError("Resume needs the original inputs, code and settings")
    elif any(p.name != ".validation.lock" for p in out.iterdir()):
        raise ValueError("Use a new output directory or --resume")

    rows = {}
    pending = []
    for key in cases:
        prior = resume_row(out, key) if args.resume else None
        if prior is None:
            pending.append(key)
        rows[key] = prior or dict(id=key, status="pending")
    if pending:
        gpt_tasks.make_client(args)  # validate endpoint and credentials before GPU work
    if not args.resume:
        save(manifest, cfg)
    print(f"{len(pending)} of {len(cases)} edits pending in {out}", flush=True)
    summary = report(out, rows)
    slots = Queue()
    for group in args.groups:
        slots.put(group)

    def task(key):
        group = slots.get()
        try:
            print(f"[start] {key} GPU {group}", flush=True)
            return execute(out, key, cases[key], cfg, group, args.gpt_base_url)
        finally:
            slots.put(group)

    with ThreadPoolExecutor(max_workers=len(args.groups)) as pool:
        futures = {pool.submit(task, key): key for key in pending}
        try:
            for future in as_completed(futures):
                try:
                    row = future.result()
                except Exception as exc:
                    row = dict(id=futures[future], status="failed", rendered=False,
                               failed_stage="scheduler", error=f"{type(exc).__name__}: {exc}"[:500])
                rows[row["id"]] = row
                summary = report(out, rows)
                print(f"[{row['status']}] {row['id']} {row['error']}", flush=True)
        finally:
            for future in futures:
                future.cancel()
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return int(summary["checks_passed"] != len(cases))


if __name__ == "__main__":
    raise SystemExit(run())
