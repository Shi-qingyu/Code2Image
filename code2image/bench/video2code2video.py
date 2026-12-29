"""Compare the PhyCoVE bottom53 inputs with their PhysCoder reconstructions.

By default each edit points to its original source clip. Use --input draft
or --input output to reconstruct the individual bottom53 edit artifacts instead.
Open index.html to browse the synchronized two-panel comparisons.
"""

import argparse
from html import escape
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from urllib.parse import quote

from ..runtime import write_json
from ..video_edit import dataset
from ..video_edit.cache import digest, read, signature
from . import physcoder_video
from .inference import positive
from .phycove_bottom53 import ROOT, selection
from .phycove_media import _ffmpeg, compare
from .video2code_services import physcoder_service


def options(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bottom53", type=Path, default=ROOT / "outputs/code2video_editing/bottom53")
    p.add_argument("--data", type=Path, default=ROOT / "data/PhyCoVE")
    p.add_argument("--input", choices=("source", "draft", "output"), default="source")
    p.add_argument("--out", type=Path, help="Default outputs/video2code2video/bottom53/<input>")
    p.add_argument("--case", action="append", help="Exact split/scene/case_id, repeatable")
    p.add_argument("--models", choices=("physcoder",), help=argparse.SUPPRESS)
    phys = p.add_argument_group("PhysCoder")
    phys.add_argument("--physcoder-mode", choices=("agent", "baseline"),
                      help="Full session or A0 alone. Default to A0 unless a PhysCoder server is configured.")
    phys.add_argument("--physcoder-python", default=os.getenv(
        "PHYSCODER_PYTHON", "conda run --no-capture-output -n physcoder python"))
    phys.add_argument("--physcoder-model", default="qwen3.8-flash-next")
    phys.add_argument("--session-seconds", type=positive, default=1800)
    visible = os.getenv("CUDA_VISIBLE_DEVICES", "0,1,2,3").split(",")
    phys.add_argument("--device", default=visible[0], help="SAM 3D and PhysCoder GPU")
    phys.add_argument("--qwen-devices", default=",".join(visible[:2]),
                      help="Local Qwen observation GPUs when bottom53 tracks are missing")
    phys.add_argument("--physcoder-vllm", default=os.getenv("PHYSCODER_VLLM_BIN"),
                      help="vLLM executable for PhysCoder/serve_qwen.sh when no external server is set")
    phys.add_argument("--physcoder-server-devices", default=",".join(visible[-2:]),
                      help="Two GPUs for the local agent server, separate from the reconstruction GPU")
    phys.add_argument("--physcoder-port", type=positive, default=8000)
    phys.add_argument("--startup-timeout", type=positive, default=3600)
    args = p.parse_args(argv)
    if args.physcoder_mode is None:
        configured = args.physcoder_vllm or os.getenv("PHYSCODER_VLLM_URL") or os.getenv("PHYSCODER_VLLM_KEY")
        args.physcoder_mode = "agent" if configured else "baseline"
    args.out = args.out or ROOT / "outputs/video2code2video/bottom53" / args.input
    for key in ("bottom53", "data", "out"):
        setattr(args, key, getattr(args, key).expanduser().resolve())
    return args


def inputs(args):
    # The fitted output tree can be incomplete. The original selection preserves
    # all 48 simulation and 5 real cases, including edits sharing one source.
    baseline, groups = selection()
    if unknown := set(args.case or []) - baseline.keys():
        raise ValueError(f"Unknown bottom53 cases: {sorted(unknown)}")
    sources = {}
    if args.input == "source":
        for split, names in groups.items():
            cases, _ = dataset.select(args.data, split, names)
            sources.update({f"{split}/{c.scene}": c.source for c in cases})
    rows, jobs = [], {}
    for case_id in baseline:
        if args.case and case_id not in args.case:
            continue
        split, scene, edit = case_id.split("/")
        root = args.bottom53 / "predicted" / split
        if args.input == "source":
            key = f"{split}/{scene}"
            video, cached = sources[key], root / "sources" / scene
        else:
            key = case_id
            video, cached = root / "cases" / scene / edit / f"{args.input}.mp4", None
        jobs[key] = video, cached
        rows.append(dict(id=case_id, key=key, input=str(video), status="pending"))
    return rows, jobs


def prepare_video(path, folder):
    """Edited clips can have a longer tail or a slightly different aspect ratio."""
    target = folder / "input.mp4"
    if not target.exists():
        with TemporaryDirectory(dir=folder) as tmp:
            staged = Path(tmp) / target.name
            _ffmpeg("-i", path, "-map", "0:v:0", "-an", "-frames:v", "96", "-vf",
                    "setpts=PTS-STARTPTS,fps=24,scale=1280:720:force_original_aspect_ratio=decrease:"
                    "force_divisible_by=2,pad=1280:720:(ow-iw)/2:(oh-ih)/2,setsar=1",
                    "-c:v", "libx264", "-crf", "15", "-pix_fmt", "yuv420p", staged)
            staged.replace(target)
    return target


def plan(args, jobs):
    """Only require an agent service when a clip still needs to be fitted."""
    settings = [args.physcoder_mode, args.physcoder_model, args.session_seconds]
    name = "physcoder-" + signature(settings)[:12]
    folders = {}
    need_render = need_fit = False
    for key, (video, _) in jobs.items():
        if not video.is_file():
            continue
        work = args.out / "clips" / key / digest(video)[:16] / name
        folders[key] = work
        if not (work / "render.mp4").is_file():
            need_render = True
            need_fit |= not (work / "selected.json").is_file()
    return folders, need_render, need_fit


def reconstruct(args, video, cached, work):
    work.mkdir(parents=True, exist_ok=True)
    if args.input != "source":
        video = prepare_video(video, work.parent)
    render = work / "render.mp4"
    if not render.is_file():
        run = physcoder_video.reconstruct(args, video, cached, work)
    else:
        run = work / read(work / "selected.json")["run"]
    comparison = work / "comparison.mp4"
    if not comparison.exists() or comparison.stat().st_mtime_ns < render.stat().st_mtime_ns:
        compare([(args.input.title(), video), (args.label, render)], comparison)
    links = {"重建视频": render, "重建代码": run / "code/reconstruct.py", "场景参数": run / "scene.json"}
    return dict(status="done", comparison=str(comparison.relative_to(args.out)),
                links={label: str(path.relative_to(args.out)) for label, path in links.items()})


def publish(args, rows):
    """Self-contained HTML with relative links. Each player has one shared clock."""
    done = sum(r["status"] == "done" for r in rows)
    cards = []
    for i, row in enumerate(rows, 1):
        links = " · ".join(f'<a href="{quote(path)}">{escape(label)}</a>'
                           for label, path in row.get("links", {}).items())
        errors = "".join(f'<p>{escape(k)} · {escape(v)}</p>' for k, v in row.get("errors", {}).items())
        player = '<small>等待重建</small>' if row["status"] == "pending" else ""
        if "comparison" in row:
            url = quote(row["comparison"])
            player = f'<video controls muted loop playsinline preload="none" src="{url}"></video>'
            links = f'<a href="{url}">并排视频</a> · ' + links
        cards.append(f'<article><h2>{i:02d}　{escape(row["id"])}</h2>{player}{errors}<div>{links}</div></article>')
    page = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Bottom53 · 视频重建</title>
<style>
body{margin:auto;max-width:1400px;background:#10151c;color:#edf3fa;font:16px/1.6 system-ui}
header{position:sticky;top:0;background:#10151cf5;z-index:1;display:flex;gap:12px;
align-items:center;justify-content:space-between;flex-wrap:wrap;padding:16px 3%}
article{padding:18px 3%;border-top:1px solid #364252;overflow-wrap:anywhere}
h2{font:500 16px monospace}a,small{color:#81dbca}video{width:100%;display:block;
aspect-ratio:896/290;background:#080b0f;object-fit:contain;margin:12px 0}
div{font-size:14px}p{color:#ffbb9d;white-space:pre-wrap}
input{background:#192635;color:inherit;border:1px solid #435568;border-radius:6px;padding:9px}
</style><header>""" + f"<b>Bottom53 · {args.input} / {args.label} · 已完成 {done}/{len(rows)}</b>" + """
<input type="search" placeholder="筛选场景或案例" aria-label="筛选场景或案例"></header>
""" + "\n".join(cards) + """
<script>
const videos = document.querySelectorAll('video');
for(const v of videos) v.onplay = () => videos.forEach(other => {if(other !== v) other.pause()});
document.querySelector('input').oninput = e => {
  for(const a of document.querySelectorAll('article')) {
    a.hidden = !a.querySelector('h2').textContent.toLowerCase().includes(e.target.value.toLowerCase());
    if(a.hidden) a.querySelector('video')?.pause();
  }
};
</script></html>"""
    with TemporaryDirectory(dir=args.out) as tmp:
        write_json(Path(tmp) / "manifest.json", rows)
        (Path(tmp) / "index.html").write_text(page, encoding="utf-8")
        for name in ("manifest.json", "index.html"):
            (Path(tmp) / name).replace(args.out / name)


def main(argv=None):
    args = options(argv)
    args.label = "PhysCoder Agent" if args.physcoder_mode == "agent" else "PhysCoder A0"
    rows, jobs = inputs(args)
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"{args.label} · {len(rows)} cases, {len(jobs)} input videos. Gallery: {args.out / 'index.html'}",
          flush=True)
    try:
        folders, need_render, need_fit = plan(args, jobs)
        with physcoder_service(args, need_render, need_fit) as auth:
            args.physcoder_auth = auth
            return run(args, rows, jobs, folders)
    except (OSError, RuntimeError) as exc:
        print(f"批处理已停止。\n{exc}", file=sys.stderr)
        return 2


def run(args, rows, jobs, folders):
    for i, (key, (video, cached)) in enumerate(jobs.items(), 1):
        print(f"[{i}/{len(jobs)}] {key}", flush=True)
        try:
            if key not in folders:
                raise FileNotFoundError(video)
            result = reconstruct(args, video, cached, folders[key])
        except Exception as exc:
            result = dict(status="failed", errors={args.label: str(exc)})
            print(f"  {exc}", file=sys.stderr)
        for row in rows:
            if row["key"] == key:
                row.update(result, method=args.label)
        publish(args, rows)
    return int(any(row["status"] != "done" for row in rows))


if __name__ == "__main__":
    sys.exit(main())
