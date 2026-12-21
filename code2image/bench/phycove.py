"""Edit PhyCoVE source clips with MiniMax-H3 and export source / GT / H3 triptychs."""

import argparse
from contextlib import ExitStack
from dataclasses import dataclass
from itertools import islice
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from . import h3, inference
from ..runtime import worker_environment


ROOT = Path(__file__).resolve().parents[2]
FPS = 24
SECONDS = 4
EDIT_PREFIX = (
    "subject_definitions:\n<Video 1> is the source video for the editing task.\n\n"
    "summary:\n[video editing] Apply the requested physical intervention to <Video 1>. "
    "Keep the same single shot, camera, lighting, background and unaffected objects.\n\n"
    "retention_analysis:\nPreserve the original motion until the intervention. From that "
    "point on, show the physical consequences for all affected objects and materials. "
    "Keep the original time scale. Do not add text or overlays.\n\n"
    "detailed_description:\n[Shot 1] The clip lasts 4 seconds at 24 fps. Frame 1 starts "
    "at 0 seconds. "
)


@dataclass(frozen=True)
class Case:
    name: str
    source: Path
    gt: Path
    instruction: str


def options(argv=None):
    parser = argparse.ArgumentParser(prog="bash scripts/run_h3_phycove_8gpu.sh", description=__doc__)
    setup = parser.add_mutually_exclusive_group()
    setup.add_argument("--install", action="store_true", help="prepare the local SGLang environment and exit")
    setup.add_argument("--check", action="store_true", help="check dependencies and inputs without installing or generating")
    parser.add_argument("--data", type=Path, default=Path("outputs/PhyCoVE"))
    parser.add_argument("--out", type=Path, default=Path("outputs/h3_phycove"))
    parser.add_argument("--subset", choices=("all", "simulation", "real"), default="all")
    parser.add_argument("--prompt-type", choices=("quantitative", "vague"), default="quantitative")
    parser.add_argument("--language", choices=("en", "zh"), default="en")
    parser.add_argument("--limit", type=inference.positive, help="first N edits in manifest order")
    parser.add_argument("--seed", type=int, default=42)
    inference.add_h3_options(parser)
    args = parser.parse_args(argv)
    args.data = args.data.expanduser().resolve()
    args.out = args.out.expanduser().resolve()
    args.devices = [d.strip() for d in args.devices.split(",") if d.strip()]
    if args.install and args.ref2va_url:
        parser.error("--install prepares a local server, omit --ref2va-url")
    if not args.ref2va_url:
        if len(args.devices) != 8 or len(set(args.devices)) != 8:
            parser.error("select eight distinct GPUs with --devices or CUDA_VISIBLE_DEVICES")
        if 8 % args.tp:
            parser.error("--tp must divide 8")
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    return args


def cases(args):
    for subset, root in (("simulation", args.data), ("real", args.data / "real")):
        if args.subset not in ("all", subset):
            continue
        manifest = json.loads((root / "benchmark_manifest.json").read_text(encoding="utf-8"))
        for edit in manifest["edits"]:
            name = edit["global_id"]
            if Path(name).parts != (edit["scene"], edit["case_id"]) or ".." in Path(name).parts:
                raise ValueError(f"Invalid PhyCoVE case ID: {name}")
            instruction = edit["prompts"][args.prompt_type][args.language].strip()
            if not instruction or edit["duration_sec"] != SECONDS:
                raise ValueError(f"Expected a {SECONDS}s clip and an edit instruction for {name}")
            yield Case(f"{subset}/{name}", root / edit["source_video"],
                       root / edit["edited_video"], instruction)


def prepare_environment(args):
    """Use the same executable and CUDA visibility for setup and server startup."""
    local = Path(os.getenv("SGLANG_ENV", ROOT / ".venv-sglang")) / "bin/sglang"
    if args.sglang == "sglang" and not shutil.which("sglang"):
        args.sglang = str(local)
    devices = ",".join(args.devices)
    if not args.ref2va_url:
        env = worker_environment(args.sglang, devices)
        env["SGLANG_MIN_GPUS"] = str(len(args.devices))
        if Path(args.sglang).absolute() != local.absolute():
            env["SGLANG_BIN"] = args.sglang
        else:
            env.pop("SGLANG_BIN", None)
            env["SGLANG_ENV"] = str(local.parent.parent)
        command = ["bash", ROOT / "scripts/setup_sglang_gpu.sh"]
        if args.check:
            command.append("--check")
        subprocess.run(command, env=env, check=True)

    # The installer may just have added FFmpeg next to the SGLang executable.
    path = worker_environment(args.sglang, devices)["PATH"]
    ffmpeg = shutil.which("ffmpeg", path=path)
    if not ffmpeg:
        raise FileNotFoundError("Install FFmpeg with libx264 to create comparison.mp4")
    encoders = subprocess.check_output([ffmpeg, "-hide_banner", "-encoders"], text=True)
    if "libx264 " not in encoders:
        raise RuntimeError(f"{ffmpeg} lacks the libx264 encoder")
    return ffmpeg


def check_inputs(args, selected):
    if not selected:
        raise ValueError(f"No PhyCoVE edits found under {args.data}")
    for case in selected:
        for video in (case.source, case.gt):
            if not video.is_file() or not video.stat().st_size:
                raise FileNotFoundError(f"Missing or empty PhyCoVE video: {video}")
    model = Path(args.model)
    if not args.ref2va_url and (model.is_absolute() or model.is_dir() or args.model.startswith(".")):
        partition = model / "Ref2VA"
        if not (partition / "model_index.json").is_file():
            raise FileNotFoundError(f"Expected {partition}/model_index.json. Set --model to the H3 root.")
        for component in ("transformer", "text_encoder"):
            folder = partition / component
            if not any(p.stat().st_size for p in folder.glob("*.safetensors")):
                raise FileNotFoundError(f"Missing H3 weights in {folder}")


def save_copy(source, target):
    if not target.exists():
        part = target.with_suffix(".part.mp4")
        shutil.copyfile(source, part)
        part.replace(target)


def compare(ffmpeg, folder):
    """Use the same four seconds on all three timelines. Keep the raw H3 output intact."""
    command = [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y"]
    filters = []
    for i, filename in enumerate(("source.mp4", "gt.mp4", "edited.mp4")):
        command.extend(["-threads", "2", "-i", folder / filename])
        filters.append(
            f"[{i}:v]setpts=PTS-STARTPTS,fps={FPS},scale=640:360:force_original_aspect_ratio=decrease,"
            f"pad=640:360:(ow-iw)/2:(oh-ih)/2,setsar=1[v{i}]"
        )
    filters.append("[v0][v1][v2]hstack=inputs=3:shortest=1")
    row = ";".join(filters)
    header = ",pad=iw:ih+40:0:40:color=0x101827"
    for i, label in enumerate(("Source", "GT", "H3 Edit")):
        header += (f",drawtext=text='{label}':fontsize=22:fontcolor=white:"
                   f"x={i * 640 + 320}-text_w/2:y=(40-text_h)/2")
    target = folder / "comparison.mp4"
    part = target.with_suffix(".part.mp4")
    output = ["-an", "-frames:v", str(FPS * SECONDS), "-c:v", "libx264", "-threads", "2",
              "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart", part]
    command.extend(["-filter_complex_threads", "2", "-filter_complex"])
    result = subprocess.run([*command, row + header, *output], stderr=subprocess.PIPE, text=True)
    if result.returncode:
        # Some static FFmpeg builds lack drawtext or system fonts.
        if "drawtext" not in result.stderr.lower() and "font" not in result.stderr.lower():
            raise RuntimeError(f"Failed to encode {target}: {result.stderr}")
        print("FFmpeg text unavailable. Columns from left to right: Source, GT, H3 Edit.", file=sys.stderr)
        subprocess.run([*command, row, *output], check=True)
    part.replace(target)


def run(args, selected, ffmpeg):
    args.out.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        url = None
        for i, case in enumerate(selected, 1):
            print(f"[{i}/{len(selected)}] {case.name}", flush=True)
            folder = args.out / case.name
            folder.mkdir(parents=True, exist_ok=True)
            edited = folder / "edited.mp4"
            params = dict(model=args.model, seed=args.seed, steps=args.steps, seconds=SECONDS,
                          reference=case.source, reference_prefix=EDIT_PREFIX, caption=case.instruction)
            if edited.is_file():
                saved = edited.with_suffix(".request.json")
                if not saved.is_file() or json.loads(saved.read_text("utf-8")) != h3.payload(**params):
                    raise ValueError(f"Different H3 request for {edited}. Choose another --out.")
            else:
                # One persistent Ref2VA service shards each request over all eight GPUs.
                if url is None:
                    url = stack.enter_context(inference.server(args, "ref2va"))
                inference.generate_video(args, url, edited, params)
            save_copy(case.source, folder / "source.mp4")
            save_copy(case.gt, folder / "gt.mp4")
            comparison = folder / "comparison.mp4"
            if not comparison.exists() or comparison.stat().st_mtime_ns < edited.stat().st_mtime_ns:
                compare(ffmpeg, folder)


def main():
    args = options()
    if args.install:
        prepare_environment(args)
        return
    selected = list(islice(cases(args), args.limit))
    check_inputs(args, selected)
    ffmpeg = prepare_environment(args)
    print(f"PhyCoVE: {len(selected)} edits, {args.model}, {ffmpeg}", flush=True)
    if not args.check:
        run(args, selected, ffmpeg)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        sys.exit(f"PhyCoVE: {exc}")
