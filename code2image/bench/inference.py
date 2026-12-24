"""Shared SGLang service lifecycle for standalone inference and benchmarks."""

import argparse
from contextlib import contextmanager
from http.client import HTTPException
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import time
from urllib.error import HTTPError

from . import h3
from ..runtime import open_service_url, worker_environment


def positive(text):
    n = int(text)
    if n <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def add_h3_options(parser):
    gpu = parser.add_argument_group("MiniMax-H3 / SGLang Diffusion")
    gpu.add_argument("--devices", default=os.environ.get("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7"))
    gpu.add_argument("--tp", type=positive, default=2)
    gpu.add_argument("--steps", type=positive, default=50)
    gpu.add_argument("--port", type=int, default=30010)
    local = Path("/mnt/geminihzceph/public/model/MiniMax-H3")
    gpu.add_argument("--model", default=os.getenv("H3_MODEL", str(local) if local.is_dir()
                                                else "MiniMaxAI/MiniMax-H3"))
    root = Path(__file__).resolve().parents[2]
    binary = Path(os.getenv("SGLANG_ENV", root / ".venv-sglang")) / "bin/sglang"
    gpu.add_argument("--sglang", default=os.getenv("SGLANG_BIN") or (
        str(binary) if os.getenv("SGLANG_ENV") or binary.is_file() else "sglang"))
    gpu.add_argument("--startup-timeout", type=positive, default=1800)
    gpu.add_argument("--request-timeout", type=positive, default=3600)
    gpu.add_argument("--ref2va-url", help="use an already running Ref2VA service (no /v1)")
    return gpu


def server_command(args, variant):
    world = len(args.devices)
    if world % args.tp:
        raise ValueError("--tp must divide the number of visible devices")
    return [
        args.sglang, "serve", "--model-path", args.model, "--model-variant", variant,
        "--num-gpus", str(world), "--tp-size", str(args.tp),
        "--ulysses-degree", str(world // args.tp), "--encoder-parallel", "auto",
        "--performance-mode", "speed", "--host", "127.0.0.1", "--port", str(args.port),
        "--master-port", str(args.port + 100), "--scheduler-port", str(args.port + 200),
        "--strict-ports",
    ]


@contextmanager
def server(args, variant):
    external = args.t2va_url if variant == "fl2va" else args.ref2va_url
    if external:
        yield external
        return
    with local_service(args, variant, server_command(args, variant), args.devices, args.port) as url:
        yield url


@contextmanager
def local_service(args, name, command, devices, port, *, env_overrides=None):
    executable = shutil.which(command[0])
    if executable is None:
        option = "--planner-url" if name == "planner" else (
            "--t2va-url" if name == "fl2va" else "--ref2va-url")
        raise FileNotFoundError(
            f"Cannot start {name}: SGLang executable {command[0]!r} not found. "
            f"Set SGLANG_BIN to the path to sglang or use {option} for an existing service.")
    env = worker_environment(executable, ",".join(devices))
    if env_overrides:
        env.update(env_overrides)
    url = f"http://127.0.0.1:{port}"
    log = args.out / f"{name}.log"
    with socket.socket() as probe:
        probe.settimeout(1)
        if probe.connect_ex(("127.0.0.1", port)) == 0:
            raise RuntimeError(f"{url} already in use. Set --port or use explicit service URLs")
    print(f"Starting {name} on {env['CUDA_VISIBLE_DEVICES']}. Log: {log}", flush=True)
    with log.open("a") as handle:
        proc = subprocess.Popen(command, env=env, stdout=handle, stderr=subprocess.STDOUT,
                                start_new_session=True)
    try:
        start = time.monotonic()
        deadline = start + args.startup_timeout
        next_notice = start + 60
        last_error = "no response"
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f"{name} exited with {proc.returncode}. See {log}")
            try:
                with open_service_url(url + "/health", timeout=5) as response:
                    if response.status == 200:
                        print(f"{name} ready after {time.monotonic() - start:.0f}s at {url}", flush=True)
                        break
                    last_error = f"HTTP {response.status}"
            except HTTPError as exc:
                # SGLang returns 503 during warmup. Liveness alone is insufficient.
                with exc:
                    last_error = f"HTTP {exc.code} {exc.reason}"
            except (OSError, HTTPException) as exc:
                last_error = str(exc)
            now = time.monotonic()
            if now >= next_notice:
                print(f"Waiting for {name} ({now - start:.0f}s), GET {url}/health: {last_error}",
                      flush=True)
                next_notice = now + 60
            time.sleep(max(0, min(3, deadline - now)))
        else:
            raise TimeoutError(f"{name} startup timed out after {args.startup_timeout}s. "
                               f"Last GET {url}/health: {last_error}. See {log}")
        yield url
    finally:
        # Signal only the group we created, never an external server.
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=45)
            # Child workers may still own GPU memory after the HTTP process exits.
            os.killpg(proc.pid, signal.SIGKILL)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()


def generate_video(args, url, path, params, *, verify=None):
    """Save the request and publish the MP4 only once the full download succeeds."""
    path.with_suffix(".request.json").write_text(
        json.dumps(h3.payload(**params), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    tmp = path.with_suffix(".part.mp4")
    h3.generate(url, output=tmp, timeout=args.request_timeout, **params)
    metadata = verify(tmp) if verify is not None else None
    tmp.replace(path)
    return metadata


def request(row, spec):
    ref = row["reference"]
    return dict(model=spec["model"], caption=row["caption"], seed=row["seed"],
                seconds=spec["seconds"], steps=spec["steps"],
                reference=Path(ref) if ref else None)


def generate(args, spec, rows):
    # Run serially within a server. The diffusion model itself is distributed.
    for variant, arms in (("fl2va", ("h3",)), ("ref2va", ("guided", "static"))):
        todo = [row for row in rows if row["arm"] in arms and not Path(row["video"]).exists()]
        if not todo:
            continue
        with server(args, variant) as url:
            for i, row in enumerate(todo, 1):
                path = Path(row["video"])
                print(f"{variant} {i}/{len(todo)} {path}", flush=True)
                generate_video(args, url, path, request(row, spec))
