"""Source video -> CodingDINO program -> dense replay and offline comparison."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import nullcontext
import hashlib
from itertools import zip_longest
import json
import os
from pathlib import Path
from queue import SimpleQueue
import shutil
from threading import BoundedSemaphore
from urllib.parse import urlsplit

from ..runtime import write_json
from . import codingdino_media as media
from . import codingdino_model as model
from .inference import positive
from .video2code_gallery import write_gallery
from .video2code_sources import BENCHMARKS, load_sources


def options(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("outputs/codingdino_phycove"))
    p.add_argument("--benchmarks", nargs="+", choices=BENCHMARKS, default=["phycove"])
    p.add_argument("--subset", choices=("all", "simulation", "real"), default="all",
                   help="Select a PhyCoVE split")
    p.add_argument("--include-ego-controls", action="store_true")
    p.add_argument("--sample-id", action="append", default=[], help="Exact source ID, repeatable")
    p.add_argument("--limit", type=positive, help="Maximum source videos across selected splits")
    p.add_argument("--samples", type=positive, default=16, help="Uniform observations per clip")
    p.add_argument("--fps", type=positive, default=24, help="Replay frame rate, duration preserved")
    p.add_argument("--edge", type=positive, default=768, help="Long edge of the rendered video")
    p.add_argument("--renderers", type=positive, default=2, help="Concurrent Chromium processes")
    p.add_argument("--render-timeout", type=positive, default=300)
    p.add_argument("--runtime", type=Path, default=Path(os.getenv("CODINGDINO_RUNTIME", ".codingdino-web")))
    p.add_argument("--node", default=os.getenv("NODE_BIN"))
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--render-only", action="store_true", help="Replay saved text without a model")
    mode.add_argument("--overwrite", action="store_true", help="Regenerate including completed samples")
    p.add_argument("--devices", default=os.getenv("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7"))
    p.add_argument("--tp", type=positive, default=4, help="GPUs per model replica")
    p.add_argument("--concurrency", type=positive, default=4, help="In-flight jobs per replica")
    p.add_argument("--port", type=positive, default=18200)
    p.add_argument("--model", default=os.getenv("CODINGDINO_MODEL", model.MODEL))
    p.add_argument("--served-name", default=model.ALIAS)
    p.add_argument("--endpoint", action="append", help="Existing OpenAI-compatible /v1 base, repeatable")
    vllm = Path(".venv-codingdino/bin/vllm")
    p.add_argument("--vllm", default=os.getenv("VLLM_BIN", str(vllm) if vllm.is_file() else "vllm"))
    p.add_argument("--context", type=positive, default=32768)
    p.add_argument("--max-tokens", type=positive, default=20480)
    p.add_argument("--startup-timeout", type=positive, default=3600)
    p.add_argument("--request-timeout", type=positive, default=1800)
    p.add_argument("--repairs", type=int, choices=range(4), default=1)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)
    args.devices = [d.strip() for d in args.devices.split(",") if d.strip()]
    if not args.render_only and not args.endpoint:
        if not args.devices or len(set(args.devices)) != len(args.devices) or len(args.devices) % args.tp:
            p.error("Select distinct GPUs with a count divisible by --tp")
        if args.max_tokens >= args.context:
            p.error("--context must leave room for the input in addition to --max-tokens")
    for url in args.endpoint or []:
        parsed = urlsplit(url)
        if not parsed.hostname or not (parsed.scheme == "https" or (
                parsed.scheme == "http" and parsed.hostname in ("127.0.0.1", "localhost", "::1"))):
            p.error("Use an HTTPS endpoint or a local HTTP server")
    if args.samples < 2 or args.edge < 32:
        p.error("Specify at least two observations and an edge of 32 pixels or more")
    args.runtime = args.runtime.resolve()
    portable = args.runtime / "node/bin/node"
    args.node = args.node or (str(portable) if portable.is_file() else "node")
    args.out = args.out.resolve()
    return args


def select(args):
    sources = load_sources(args.data, args.benchmarks, include_ego_controls=args.include_ego_controls)
    if args.subset != "all":
        sources = [s for s in sources if s.benchmark == "phycove" and s.split == args.subset]
    if args.sample_id:
        missing = set(args.sample_id) - {s.sample_id for s in sources}
        if missing:
            raise ValueError(f"Unknown source IDs in this selection: {sorted(missing)}")
        sources = [s for s in sources if s.sample_id in args.sample_id]
    if not sources:
        raise ValueError("No matching videos")
    # Small previews should contain both real and simulated examples.
    groups = {}
    for s in sources:
        groups.setdefault((s.benchmark, s.split), []).append(s)
    return [s for batch in zip_longest(*groups.values()) for s in batch if s is not None][:args.limit]


def _digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _save(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    if isinstance(value, str):
        tmp.write_text(value, encoding="utf-8")
    else:
        write_json(tmp, value)
    tmp.replace(path)


def describe(args, s):
    folder = Path(s.benchmark) / s.split / s.sample_id
    path = args.out / folder
    row = dict(benchmark=s.benchmark, split=s.split, sample_id=s.sample_id, source=str(s.video),
               folder=folder.as_posix(), status="pending")
    try:
        stat = s.video.stat()
    except OSError as exc:
        return dict(row, status="failed", error=str(exc))
    row["settings"] = dict(size=stat.st_size, mtime_ns=stat.st_mtime_ns, fps=args.fps, edge=args.edge,
                           samples=args.samples, model=args.model, alias=args.served_name, seed=args.seed,
                           max_tokens=args.max_tokens, prompt=_digest(model.PROMPT))
    receipt = path / "result.json"
    if not args.overwrite and not args.render_only and receipt.is_file():
        old = json.loads(receipt.read_text(encoding="utf-8"))
        code = path / "scene.html.txt"
        if (old.get("source") == row["source"] and old.get("settings") == row["settings"]
                and code.is_file() and old.get("code_sha256") == _digest(code.read_text(encoding="utf-8"))):
            if old.get("status") == "done" and all(
                (path / name).is_file() and (path / name).stat().st_size
                for name in ("render.mp4", "comparison.mp4", "poster.jpg")
            ):
                return old
            if "browserType.launch" in old.get("error", ""):
                row["resume_render"] = True
    return row


def process(args, row, servers, slots):
    folder = args.out / row["folder"]
    folder.mkdir(parents=True, exist_ok=True)
    code = folder / "scene.html.txt"
    source = Path(row["source"])
    result = dict(row, status="running")
    _save(folder / "result.json", result)
    replay = args.render_only or row.get("resume_render", False)
    try:
        clip = media.timeline(source, args.fps, args.edge, args.samples)
        result.update(clip, timestamps=[i / args.fps for i in clip["indices"]])
        if replay:
            html = code.read_text(encoding="utf-8")
            result["replayed"] = True
        else:
            images = media.observations(source, clip)
            html = ""
        error = ""
        attempts = 1 if replay else 1 + args.repairs
        for attempt in range(attempts):
            try:
                if not replay:
                    endpoint = servers.get()
                    try:
                        result["attempts"] = attempt + 1
                        html = model.generate(args, endpoint, clip, images, folder, attempt, html, error)
                    finally:
                        servers.put(endpoint)
                    # Keep generated source inert even when served by an HTTP file server.
                    _save(code, html)
                result["code_sha256"] = _digest(html)
                with slots:
                    media.render(html, clip, folder / "render.mp4", node=args.node,
                                 runtime=args.runtime, timeout=args.render_timeout)
                break
            except media.SceneError as exc:
                error = str(exc)
                _save(folder / f"render-error-{attempt}.txt", error)
                if attempt + 1 == attempts:
                    raise
        media.previews(source, folder, row["folder"], clip)
        result["status"] = "done"
    except Exception as exc:
        result.update(status="failed", error=f"{type(exc).__name__}: {exc}"[:2400])
    _save(folder / "result.json", result)
    return result


def publish(out, rows):
    _save(out / "manifest.json", rows)
    write_gallery(out, rows)


def require_runtime(args, needs_model):
    missing = []
    if not shutil.which(args.node):
        missing.append(f"Node.js ({args.node})")
    for entry in ("node_modules/playwright/cli.js", "node_modules/three/build/three.module.js"):
        if not (args.runtime / entry).is_file():
            missing.append(str(args.runtime / entry))
    if not any((args.runtime / "browsers").glob("chromium*")):
        missing.append(f"Playwright Chromium ({args.runtime / 'browsers'})")
    web_only = not needs_model or args.endpoint
    if not web_only and not shutil.which(args.vllm):
        missing.append(f"vLLM ({args.vllm})")
    if missing:
        setup = "bash scripts/setup_codingdino.sh" + (" --web-only" if web_only else "")
        raise SystemExit(f"Missing dependencies: {', '.join(missing)}. Run {setup} before retrying.")
    print("Checking Chromium, Three.js, WebGL2 and FFmpeg before starting the batch...", flush=True)
    try:
        media.check_renderer(args.node, args.runtime, args.render_timeout)
    except (RuntimeError, ValueError, OSError) as exc:
        raise SystemExit(f"Renderer startup failed. Existing results were preserved.\n{exc}") from exc


def main(argv=None):
    args = options(argv)
    sources = select(args)
    args.out.mkdir(parents=True, exist_ok=True)
    rows = [describe(args, s) for s in sources]
    work = [i for i, row in enumerate(rows) if row["status"] == "pending"]
    needs_model = not args.render_only and any(not rows[i].get("resume_render") for i in work)
    if work:
        require_runtime(args, needs_model)
        if not needs_model:
            print(f"Replaying {len(work)} saved programs without vLLM.", flush=True)
    print(f"{len(rows)} sources, {len(work)} pending. Gallery: {args.out / 'index.html'}", flush=True)
    publish(args.out, rows)
    if work:
        slots = BoundedSemaphore(args.renderers)
        servers = SimpleQueue()
        with (model.endpoints(args) if needs_model else nullcontext([])) as urls:
            for _ in range(args.concurrency):
                for url in urls:
                    servers.put(url)
            workers = args.concurrency * len(urls) if needs_model else args.renderers
            with ThreadPoolExecutor(max_workers=workers) as pool:
                tasks = {pool.submit(process, args, rows[i], servers, slots): i for i in work}
                try:
                    for n, future in enumerate(as_completed(tasks), 1):
                        i = tasks[future]
                        rows[i] = result = future.result()
                        print(f"[{n}/{len(work)}] {result['folder']} {result['status']} "
                              f"{result.get('error', '')[:260]}", flush=True)
                        publish(args.out, rows)
                finally:
                    for task in tasks:
                        task.cancel()
    counts = Counter(row["status"] for row in rows)
    print(f"Done: {counts['done']}. Failed: {counts['failed']}. See {args.out / 'manifest.json'}")
    if counts["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
