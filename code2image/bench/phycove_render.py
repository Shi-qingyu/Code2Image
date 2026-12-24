"""PhyCoVE source-aware H3 rendering with local Qwen3.8-27B prompt enhancement."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import imageio_ffmpeg

from ..runtime import run_worker, write_json
from . import h3, inference, phycove, phycove_draft, phycove_media, phycove_pe


ROOT = phycove.ROOT
QWEN = ROOT.parents[1] / "reward_model/VideoReward/checkpoints/Qwen/Qwen3.8-27B"
PILOT = (
    "ball_box_rebound/edit_low_restitution",
    "ball_box_rebound/edit_remove_football_at_2s",
    "soccer_ball_collision/edit_add_midpoint_ball",
    "basketball_court_bounce/edit_restitution_at_1s",
    "ball_block_building/edit_fast_ball",
    "domino_chain/edit_remove_D03",
)
ARMS = ("dual", "draft_text", "source")


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "enhance", "generate", "compare", "run"))
    parser.add_argument("--data", type=Path, default=Path("outputs/PhyCoVE"))
    parser.add_argument("--out", type=Path, default=Path("outputs/phycove_render"))
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--suite", choices=("pilot", "rigid"), default="pilot")
    group.add_argument("--case", action="append", help="scene/case_id, repeatable")
    parser.add_argument("--draft-root", type=Path, help="use existing drafts at DIR/scene/case_id.mp4")
    layout = parser.add_mutually_exclusive_group()
    layout.add_argument("--no-preview", action="store_true",
                        help="prepare inputs without decoding the target or writing comparisons")
    layout.add_argument("--triptych", action="store_true",
                        help="write only Source | Target | Output for each H3 result (run or compare)")
    parser.add_argument("--limit", type=inference.positive)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=["dual"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pe-model", type=Path, default=QWEN)
    parser.add_argument("--pe-python", default=os.getenv("VLM_PYTHON", str(ROOT / ".venv-qwen-image/bin/python")))
    parser.add_argument("--pe-samples", type=inference.positive, default=12, help="frames per clip")
    parser.add_argument("--pe-devices", help="comma-separated GPU IDs, default first two visible")
    parser.add_argument("--baseline", type=Path, default=Path("outputs/h3_phycove/simulation"),
                        help="optional previously rendered source-only results for comparison")
    inference.add_h3_options(parser)
    args = parser.parse_args(argv)
    if args.triptych and args.stage not in ("run", "compare"):
        parser.error("--triptych requires run or compare")
    for key in ("data", "out", "pe_model", "baseline", "draft_root"):
        val = getattr(args, key)
        if val:
            setattr(args, key, val.expanduser().resolve())
    args.devices = [s.strip() for s in args.devices.split(",") if s.strip()]
    args.pe_devices = args.pe_devices or ",".join(args.devices[:2])
    if len(set(args.arms)) != len(args.arms) or args.seed < 0 or not 2 <= args.pe_samples <= 96:
        parser.error("use distinct arms, a nonnegative seed and 2–96 PE samples")
    return args


def read(path):
    return json.loads(path.read_text("utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def select(args):
    edits = read(args.data / "benchmark_manifest.json")["edits"]
    index = {e["global_id"]: e for e in edits}
    ids = args.case or (PILOT if args.suite == "pilot" else [
        name for name, e in index.items() if e["interaction_category"] == "rigid_rigid"])
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Expected distinct PhyCoVE case IDs")
    for name in ids[:args.limit]:
        edit = index.get(name)
        if (not edit or Path(name).parts != (edit["scene"], edit["case_id"])
                or ".." in Path(name).parts or edit["duration_sec"] != phycove.SECONDS):
            raise ValueError(f"Invalid PhyCoVE case {name!r}")
        if not args.draft_root and edit["interaction_category"] != "rigid_rigid":
            raise ValueError(f"Provide --draft-root for non-rigid case {name}")
        yield edit


def prepare(args, edit):
    """The edited RGB video is never decoded to make a draft or a prompt."""
    name = edit["global_id"]
    folder = args.out / "cases" / name
    folder.mkdir(parents=True, exist_ok=True)
    source = (args.data / edit["source_video"]).resolve()
    instruction = edit["prompts"]["quantitative"]["en"].strip()
    if not instruction:
        raise ValueError(f"Missing edit instruction for {name}")
    if args.draft_root:
        draft = (args.draft_root / (name + ".mp4")).resolve()
        if draft == (args.data / edit["edited_video"]).resolve():
            raise ValueError("The target RGB video cannot be used as a draft")
        provenance = {"mode": "external"}
    else:
        draft = folder / "draft.mp4"
        transforms = args.data / edit["ground_truth"]
        provenance = {"mode": "oracle_rigid", "transforms_sha256": digest(transforms),
                      "renderer_sha256": digest(Path(phycove_draft.__file__))}
    inputs = dict(case=name, instruction=instruction, source=str(source), source_sha256=digest(source),
                  draft=str(draft), provenance=provenance)
    record = folder / "inputs.json"
    if record.exists():
        saved = read(record)
        if (any(saved[k] != v for k, v in inputs.items()) or saved["draft_sha256"] != digest(draft)
                or saved["draft_sha256"] == edit.get("video_sha256")):
            raise ValueError(f"Inputs changed for {name}. Choose a separate --out")
        return saved
    if not args.draft_root:
        inputs["geometry"] = phycove_draft.render(transforms, draft, edit["scene"], edit["case_id"])
    inputs["draft_sha256"] = digest(draft)
    if inputs["draft_sha256"] in (inputs["source_sha256"], edit.get("video_sha256")):
        raise ValueError(f"Draft matches source or target RGB for {name}")
    inputs["source_info"] = phycove_media.check_clip(source)
    inputs["draft_info"] = phycove_media.check_clip(draft)
    part = record.with_suffix(".part.json")
    write_json(part, inputs)
    part.replace(record)
    return inputs


def prompt(instruction, pe, dual):
    text = phycove_pe.validate_text(pe)
    definitions = "<Video 1> is the source video. Use it for object identities, materials, setting and camera."
    task = "[video editing]"
    retention = ("<Video 1>: preserve background, lighting, framing, camera motion and unaffected "
                 "objects. Keep the original timing up to the intervention.")
    if dual:
        definitions += "\n<Video 2> is a synchronized proxy of the edited motion."
        task = "[video editing + reference generation]"
        retention += ("\n<Video 2>: follow the edited positions, rotations, visibility, contact times "
                      "and trajectories in preference to conflicting source motion. Ignore proxy "
                      "colors, markings, shading and background.")
    return (f"subject_definitions:\n{definitions}\n\nsummary:\n{task} Edit <Video 1>. {instruction}\n\n"
            f"retention_analysis:\n{retention}\n\ndetailed_description:\n"
            f"[Shot 1] One continuous photorealistic 4-second shot, 24 fps, frame 1 at 0 seconds. "
            f"{text['scene']} {text['motion']} No cuts, overlays or retiming.\n\n"
            "overall_soundscape:\nNatural ambience and synchronized physical sounds.\n\n"
            "non_diegetic_music:\nNone.")


def pe_item(args, case, arm):
    guided = arm != "source"
    path = args.out / "cases" / case["case"] / ("pe_dual.json" if guided else "pe_source.json")
    signature = dict(model=str(args.pe_model), samples=args.pe_samples, instruction=case["instruction"],
                     source_sha256=case["source_sha256"], draft_sha256=case["draft_sha256"] if guided else None,
                     worker_sha256=digest(Path(phycove_pe.__file__)))
    return dict(source=case["source"], draft=case["draft"] if guided else None,
                instruction=case["instruction"], output=str(path), signature=signature)


def read_pe(item):
    path = Path(item["output"])
    if not path.exists():
        raise FileNotFoundError(f"Run enhance first. Missing {path}")
    pe = read(path)
    if pe.get("signature") != item["signature"]:
        raise ValueError(f"Stale prompt at {path}. Choose a separate --out")
    return phycove_pe.validate_text(pe)


def enhance(args, cases):
    pending = {}
    for case in cases:
        for arm in args.arms:
            item = pe_item(args, case, arm)
            if Path(item["output"]).is_file():
                read_pe(item)
            else:
                pending[item["output"]] = item
    if pending:
        if not (args.pe_model / "config.json").is_file():
            raise FileNotFoundError(f"Set --pe-model to local Qwen3.8-27B weights: {args.pe_model}")
        job = dict(model=str(args.pe_model), ffmpeg=imageio_ffmpeg.get_ffmpeg_exe(),
                   samples=args.pe_samples, items=list(pending.values()))
        run_worker(args.pe_python, "bench.phycove_pe", job, args.pe_devices)
        for item in pending.values():
            read_pe(item)


def video_path(args, case, arm):
    mode = case["provenance"]["mode"]
    model = f"h3_{mode}_{arm}_s{args.seed}"
    return (args.out / "predictions/PhyCoVE/quantitative_en" / model / "videos"
            / (case["case"] + ".mp4"))


def parameters(args, case, arm):
    pe = read_pe(pe_item(args, case, arm))
    dual = arm == "dual"
    return dict(model=args.model, seed=args.seed, steps=args.steps, seconds=phycove.SECONDS,
                caption=prompt(case["instruction"], pe, dual), reference_prefix="",
                source_reference=Path(case["source"]) if dual else None,
                reference=Path(case["draft"] if dual else case["source"]))


def check_generated(path):
    return phycove_media.check_clip(path, generated=True)


def generate(args, cases):
    pending = []
    for case in cases:
        for arm in args.arms:
            params = parameters(args, case, arm)
            path = video_path(args, case, arm)
            if path.exists():
                if read(path.with_suffix(".request.json")) != h3.payload(**params):
                    raise ValueError(f"Request changed for {path}. Choose a separate --out")
                check_generated(path)
            else:
                pending.append((path, params))
    if not pending:
        return
    if not args.ref2va_url and (not args.devices or len(set(args.devices)) != len(args.devices)):
        raise ValueError("Select distinct devices for local H3")
    with inference.server(args, "ref2va") as url:
        for i, (path, params) in enumerate(pending, 1):
            print(f"[H3 {i}/{len(pending)}] {path}", flush=True)
            path.parent.mkdir(parents=True, exist_ok=True)
            inference.generate_video(args, url, path, params, verify=check_generated)


def triptych(source, target, output, destination):
    """Only this post-generation step needs the target clip."""
    phycove_media.check_clip(target)
    check_generated(output)
    phycove_media.compare([("Source", source), ("Target", target), ("Output", output)], destination)


def compare(args, edit, case):
    name = case["case"]
    folder = args.out / "cases" / name
    panels = [("Source", Path(case["source"])),
              ("Oracle draft" if not args.draft_root else "Draft", Path(case["draft"]))]
    gt = ("Target (evaluation only)", args.data / edit["edited_video"])
    baseline = args.baseline / name / "edited.mp4"
    if baseline.exists():
        panels.append(("H3 source (existing)", baseline))
    if args.stage == "prepare":
        phycove_media.compare([*panels, gt], folder / "preview.mp4")
        return
    for arm in args.arms:
        candidate = video_path(args, case, arm)
        if not candidate.is_file():
            raise FileNotFoundError(candidate)
        destination = folder / f"comparison_{arm}_s{args.seed}.mp4"
        if args.triptych:
            triptych(Path(case["source"]), gt[1], candidate, destination)
        else:
            phycove_media.compare([*panels, (f"H3 + Qwen ({arm})", candidate), gt], destination)


def main(argv=None):
    args = options(argv)
    edits = list(select(args))
    cases = []
    for i, edit in enumerate(edits, 1):
        print(f"[inputs {i}/{len(edits)}] {edit['global_id']}", flush=True)
        cases.append(prepare(args, edit))
    if args.case is None and args.limit is None:
        index = args.out / f"{args.suite}.jsonl"
        index.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in cases), "utf-8")
    if args.stage in ("enhance", "run"):
        enhance(args, cases)
    if args.stage in ("generate", "run"):
        generate(args, cases)
    if args.stage == "compare" or (args.stage in ("prepare", "run") and not args.no_preview):
        for edit, case in zip(edits, cases):
            compare(args, edit, case)
    print(f"{args.stage}: {len(cases)} cases in {args.out}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as exc:
        sys.exit(f"PhyCoVE render: {exc}")
