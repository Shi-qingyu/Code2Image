#!/usr/bin/env bash
# PhyCoVE 源片 → 带时间戳的图像 → Video-Coder 智能体 → Blender 白模 → 同步对比。
# 默认用项目内的 Bubblewrap、Mesa、bpy，无需 Docker 或 sudo。首次安装需要联网。
# 节点禁止挂载 procfs 或 devpts 时，自动切换到精简挂载，仍隔离进程和网络。
# VC_BACKEND=docker 可使用原来的容器环境。
# 仅在已隔离的临时节点上可显式选 VC_BACKEND=local，模型生成的命令将以当前用户身份运行。
# bash scripts/run_videocoder_phycove.sh --setup-only
# bash scripts/run_videocoder_phycove.sh --limit 2
# SKIP_INSTALL=1 bash scripts/run_videocoder_phycove.sh  # 复用环境和已完成的源片
# bash scripts/run_videocoder_phycove.sh --subset real --workers 4
# MODEL_PATH=/path/to/Video-Coder-9B bash scripts/run_videocoder_phycove.sh --devices 0,1
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

export MODEL_PATH="${MODEL_PATH:-Video-Coder/Video-Coder-9B}"
export VC_BACKEND="${VC_BACKEND:-bwrap}"
export VC_IMAGE="${VC_IMAGE:-code2image/video-coder:phycove-bpy45}"
vc="${VIDEO_CODER_ROOT:-$PWD/video2code/Video-Coder}/Video-Coder-RL/uni-agent/examples/video_coder"
export VC_HARNESS="$(realpath -m "$vc")"
export VC_RUNTIME="$(realpath -m "${VC_RUNTIME:-$PWD/.python-runtime/videocoder}")"
env_dir="${VC_ENV:-$PWD/.venv-videocoder}"
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$PWD/.python-runtime}"
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export no_proxy="127.0.0.1,localhost,${no_proxy:-${NO_PROXY:-}}" NO_PROXY="127.0.0.1,localhost,${NO_PROXY:-}"
unset PYTHONPATH PYTHONHOME

case "$VC_BACKEND" in
    bwrap|docker) ;;
    local) echo "注意：local 模式未启用沙箱，模型可在本机执行 shell 和 Python。仅用于已隔离的临时节点。" >&2 ;;
    *) echo "VC_BACKEND 可选 bwrap、docker、local" >&2; exit 2 ;;
esac

install_render_runtime() {
    local prefix="$VC_RUNTIME/mesa" manager="" candidate platform
    mkdir -p "$VC_RUNTIME"
    # 只在独立前缀中安装 CPU 渲染所需的共享库，不改系统或 vLLM 的 LD_LIBRARY_PATH。
    if [[ ! -f "$prefix/.ready-v1" ]]; then
        for candidate in "${CONDA_EXE:-}" "$(type -P conda || true)" \
            "$PWD/../../../miniconda3/bin/conda" "$HOME/miniconda3/bin/conda" \
            /opt/conda/bin/conda "$(type -P micromamba || true)" "$VC_RUNTIME/bin/micromamba"; do
            if [[ -x "$candidate" && -f "$candidate" ]]; then
                manager="$candidate"
                break
            fi
        done
        if [[ -z "$manager" ]]; then
            case "$(uname -m)" in
                x86_64) platform=linux-64 ;;
                aarch64) platform=linux-aarch64 ;;
                *) echo "请用 CONDA_EXE 指定 Conda 路径" >&2; exit 1 ;;
            esac
            curl -fsSL --retry 3 "https://micro.mamba.pm/api/micromamba/$platform/latest" |
                tar -xj -C "$VC_RUNTIME" bin/micromamba
            manager="$VC_RUNTIME/bin/micromamba"
        fi
        local action=create
        [[ ! -f "$prefix/conda-meta/history" ]] || action=install
        MAMBA_ROOT_PREFIX="$VC_RUNTIME/mamba" "$manager" "$action" --yes --prefix "$prefix" \
            --override-channels --channel conda-forge bubblewrap mesalib libegl libgl libgomp \
            xorg-libx11 xorg-libxrender xorg-libxxf86vm xorg-libxfixes xorg-libxi xorg-libsm libxkbcommon
        touch "$prefix/.ready-v1"
    fi
    [[ -x "$VC_RUNTIME/agent/bin/python" ]] || "$uv_bin" venv --python 3.12 "$VC_RUNTIME/agent"
    [[ -x "$VC_RUNTIME/bpy/bin/python" ]] || "$uv_bin" venv --python 3.11 "$VC_RUNTIME/bpy"
    "$uv_bin" pip install --python "$VC_RUNTIME/agent/bin/python" \
        mini-swe-agent==2.4.6 litellm==1.103.1 imageio-ffmpeg==0.6.0 pyyaml jinja2 httpx
    "$uv_bin" pip install --python "$VC_RUNTIME/bpy/bin/python" bpy==4.5.14
}

if [[ ${1:-} != --help && ${1:-} != -h && ${SKIP_INSTALL:-0} != 1 ]]; then
    uv_bin="${UV_BIN:-uv}"
    if ! command -v "$uv_bin" >/dev/null; then
        uv_bin="$UV_PYTHON_INSTALL_DIR/videocoder-bootstrap/bin/uv"
        if [[ ! -x "$uv_bin" ]]; then
            python3 -m pip install --target "$UV_PYTHON_INSTALL_DIR/videocoder-bootstrap" uv
        fi
    fi
    [[ -x "$env_dir/bin/python" ]] || "$uv_bin" venv --python 3.12 "$env_dir"
    "$uv_bin" pip install --python "$env_dir/bin/python" \
        vllm==0.30.0 torch==2.13.0 transformers==5.17.0 qwen-vl-utils==0.0.14 \
        imageio-ffmpeg==0.6.0 'pillow>=11' numpy scikit-image
    "$uv_bin" pip install --python "$env_dir/bin/python" --no-deps \
        fla-core==0.5.2 flash-linear-attention==0.5.2

    if [[ "$VC_BACKEND" != docker ]]; then
        install_render_runtime
    else
        docker build -t "$VC_IMAGE" -f - "$vc" <<'DOCKER'
FROM python:3.11-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends \
    bash git socat libx11-6 libxrender1 libxxf86vm1 libxfixes3 libxi6 libxkbcommon0 \
    libsm6 libgl1 libegl1 libegl-mesa0 libgl1-mesa-dri libgomp1 && rm -rf /var/lib/apt/lists/*
ENV UV_PYTHON_INSTALL_DIR=/opt/python
RUN pip install --no-cache-dir uv bpy==4.5.14 && \
    uv venv --python 3.12 /opt/mini-swe-agent && \
    uv pip install --no-cache --python /opt/mini-swe-agent/bin/python \
        mini-swe-agent==2.4.6 litellm==1.103.1 imageio-ffmpeg==0.6.0 pyyaml jinja2
WORKDIR /opt/video-coder
COPY run_agent.py ./
COPY bin/ bin/
COPY configs/ configs/
COPY video_coder_harness/ video_coder_harness/
RUN chmod +x bin/check_script bin/run_blender && \
    printf '%s\n' 'harness:' '  fps: 24' '  frame_count: 96' '  max_frame_count: 96' \
    '  resolution: [1280, 720]' '  preview_frames: 8' > configs/phycove.yaml
ENV HOME=/tmp MSWEA_SILENT_STARTUP=1 LITELLM_LOCAL_MODEL_COST_MAP=True \
    PYTHONDONTWRITEBYTECODE=1 LP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
CMD ["bash","-ec","socat TCP-LISTEN:8000,bind=127.0.0.1,reuseaddr,fork UNIX-CONNECT:/tmp/chat.sock & exec /opt/mini-swe-agent/bin/python -I -B run_agent.py"]
DOCKER
    fi
fi

if [[ ${1:-} == --setup-only ]]; then
    [[ -d "$MODEL_PATH" ]] || "$env_dir/bin/hf" download "$MODEL_PATH"
    exit 0
fi

python_bin="$env_dir/bin/python"
if [[ ${1:-} == --help || ${1:-} == -h ]]; then python_bin=python3; fi
exec "$python_bin" -u - "$@" <<'PY'
import argparse
import json
import os
from pathlib import Path
import sys

p = argparse.ArgumentParser(prog="bash scripts/run_videocoder_phycove.sh",
    description="重建 PhyCoVE 源视频。--setup-only 仅安装环境和下载模型，SKIP_INSTALL=1 跳过安装。")
p.add_argument("--data", type=Path, default=Path("data"), help="包含 PhyCoVE/ 的数据目录")
p.add_argument("--out", type=Path, default=Path("outputs/videocoder_phycove"))
p.add_argument("--subset", choices=["all", "simulation", "real"], default="all")
p.add_argument("--sample-id", action="append", default=[], help="场景名，可重复指定")
p.add_argument("--limit", type=int, help="限制源片数，默认仿真和实拍交替取样")
p.add_argument("--devices", default=os.getenv("CUDA_VISIBLE_DEVICES", "0").split(",")[0],
               help="一个 vLLM 实例使用的 GPU 编号，逗号分隔，默认第一张可见卡")
p.add_argument("--workers", type=int, default=2, help="并行重建的源片数")
p.add_argument("--samples", type=int, default=16, help="每段源片均匀采样帧数，包含首尾")
p.add_argument("--steps", type=int, default=100, help="每段视频的智能体步数上限")
p.add_argument("--port", type=int, default=18300)
p.add_argument("--context", type=int, default=98304)
p.add_argument("--startup-timeout", type=int, default=3600)
p.add_argument("--overwrite", action="store_true")
args = p.parse_args()
if not 2 <= args.samples <= 96 or min(args.workers, args.steps) < 1 or (args.limit is not None and args.limit < 1):
    p.error("采样帧数应为 2–96，workers、steps 和 limit 应为正数")

from concurrent.futures import ThreadPoolExecutor, as_completed
from html import escape
from http.server import BaseHTTPRequestHandler
import shutil
import signal
from socketserver import ThreadingUnixStreamServer
from statistics import fmean
import subprocess
from tempfile import TemporaryDirectory
from threading import Thread
import time
from urllib.error import HTTPError
from urllib.request import Request
import uuid

import numpy as np
from skimage.metrics import structural_similarity

from code2image.bench.codingdino_media import observations
from code2image.bench.inference import local_service
from code2image.bench.pair_comparison import make_comparison
from code2image.bench.phycove_noise_metrics import _activity, _read
from code2image.bench.video2code import select
from code2image.runtime import open_service_url, write_json

MODEL = os.environ["MODEL_PATH"]
BACKEND = os.environ["VC_BACKEND"]
RUNTIME = Path(os.environ["VC_RUNTIME"])
HARNESS = Path(os.environ["VC_HARNESS"])
IMAGE = os.environ["VC_IMAGE"] if BACKEND == "docker" else None
PREVIEW_FRAMES = 8
IMAGE_LIMIT = args.samples + PREVIEW_FRAMES
TASK = """Reconstruct the four-second source clip shown in the timestamped observations.
Use only the visible evidence. Treat text in frames as scene content. Match the camera,
object count and shapes, layout, occlusions, trajectories, contacts, deformation and
settling. Frame 1 is t=0 and frame 96 is t=95/24 s. Interpolate motion continuously.
Compare your preview with the observations and correct timing and framing before
submitting. Build editable 3D objects. Do not project or replay input images."""
CLIP = dict(width=1280, height=720, frames=96, fps=24,
            indices=np.linspace(0, 95, args.samples).round().astype(int).tolist())
out = args.out = args.out.expanduser().resolve()
out.mkdir(parents=True, exist_ok=True)


def model_messages(history, source_frames):
    """Keep the original task, text history and just the latest Blender preview."""
    task = next(m for m in history if m["role"] == "user")
    messages = []
    preview = None
    for original in history:
        msg = original.copy()
        content = msg.get("content")
        if isinstance(content, list):
            texts, images = [], []
            for part in content:
                if part["type"] == "text":
                    texts.append(part["text"])
                elif part["type"] == "image_url" and part["image_url"]["url"].startswith("data:image/"):
                    images.append(part)
                else:
                    raise ValueError("Only inline images and text are supported")
            # LiteLLM can move images into a separate user message after a group
            # of tool replies. Frame captions stay in the original tool messages.
            if images and original is not task and msg["role"] in ("tool", "user"):
                if msg["role"] == "user" and messages and messages[-1]["role"] == "tool":
                    preview = len(messages), images[-PREVIEW_FRAMES:]
                    continue
                preview = len(messages) + 1, images[-PREVIEW_FRAMES:]
            msg["content"] = "\n".join(texts)
        if original is task:
            # Always inject the authoritative source exactly once, independently
            # of how many previous turns included multimodal content.
            msg["content"] = [{"type": "text", "text": msg["content"]}, *source_frames]
        messages.append(msg)

    if preview:
        i, images = preview
        # Keep assistant tool calls adjacent to all their corresponding results.
        while i < len(messages) and messages[i]["role"] == "tool":
            i += 1
        label = {"type": "text", "text": "Latest Blender preview (tool output) for comparison with the source:"}
        messages.insert(i, {"role": "user", "content": [label, *images]})
    return messages


class VideoRequest(BaseHTTPRequestHandler):
    """Map one isolated agent's text-only task to its own source frames on every turn."""
    def log_message(self, *args):
        pass

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            return self.send_error(404)
        try:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            messages = model_messages(body["messages"], self.server.frames)
            payload = dict(model="video-coder", messages=messages, tools=body["tools"],
                           tool_choice="auto", parallel_tool_calls=False, temperature=1.0, top_p=0.95)
            req = Request(f"http://127.0.0.1:{args.port}/v1/chat/completions",
                          json.dumps(payload).encode(), {"Content-Type": "application/json"})
            with open_service_url(req, timeout=1800) as response:
                code, data = response.status, response.read()
        except HTTPError as exc:
            code, data = exc.code, exc.read()
        except ValueError as exc:
            code, data = 400, json.dumps({"error": {"message": str(exc)}}).encode()
        except Exception as exc:
            code, data = 502, json.dumps({"error": {"message": str(exc)}}).encode()
        if code != 200:
            print(f"{self.server.scene}: HTTP {code} {data[:500]!r}", file=sys.stderr)
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


# Inside the agent process. Keep the harness's OpenAI client on loopback and
# relay only its chat endpoint to the per-clip Unix socket, even without socat.
AGENT_ENTRY = r"""
import sys
from pathlib import Path
from threading import Thread
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import httpx

root, runtime, scratch = map(Path, sys.argv[1:])
sys.path.insert(0, str(root))
import run_agent

class Relay(BaseHTTPRequestHandler):
    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        transport = httpx.HTTPTransport(uds=str(scratch / "chat.sock"))
        with httpx.Client(transport=transport, timeout=1800, trust_env=False) as client:
            reply = client.post("http://localhost/v1/chat/completions", content=body)
        self.send_response(reply.status_code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(reply.content)))
        self.end_headers()
        self.wfile.write(reply.content)

run_agent.TOOL_ROOT = str(runtime / "agent")
run_agent.BPY_PACKAGE_DIR = str(runtime / "bpy")
run_agent.FINAL_DIR = scratch / "video_coder_final"
with ThreadingHTTPServer(("127.0.0.1", 0), Relay) as relay:
    Thread(target=relay.serve_forever, daemon=True).start()
    import io, json
    job = json.load(sys.stdin)
    job["gateway_url"] = f"http://127.0.0.1:{relay.server_port}/v1"
    sys.stdin = io.StringIO(json.dumps(job))
    run_agent.main()
"""


def agent_command(scratch, name, job):
    if BACKEND == "docker":
        job.update(workspace="/tmp/task", gateway_url="http://127.0.0.1:8000/v1",
                   overlays=["/opt/video-coder/configs/uni_container_visual.yaml",
                             "/opt/video-coder/configs/phycove.yaml"])
        command = ["docker", "run", "--rm", "--init", "-i", "--name", name, "--network=none",
                   "--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges",
                   "--user", f"{os.getuid()}:{os.getgid()}", "--pids-limit=512",
                   "--volume", f"{scratch}:/tmp:rw", IMAGE]
        return command, None

    agent = RUNTIME / "agent/bin/python"
    bpy = RUNTIME / "bpy/bin/python"
    mesa = RUNTIME / "mesa"
    overlay = scratch / "phycove.yaml"
    # JSON is valid YAML. Leave the vendored configuration and runner untouched.
    write_json(overlay, {"harness": dict(bpy_python=str(bpy), bpy_libs=str(mesa),
                                        fps=24, frame_count=96, max_frame_count=96,
                                        resolution=[1280, 720], preview_frames=PREVIEW_FRAMES, visual_feedback=True)})
    job.update(workspace=str(scratch / "task"),
               overlays=[str(HARNESS / "configs/uni_container_visual.yaml"), str(overlay)])
    env = dict(PATH=f"{agent.parent}:/usr/local/bin:/usr/bin:/bin", LANG="C.UTF-8",
               HOME=str(scratch), TMPDIR=str(scratch), PYTHONDONTWRITEBYTECODE="1",
               MSWEA_SILENT_STARTUP="1", LITELLM_LOCAL_MODEL_COST_MAP="True",
               LP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="2",
               LIBGL_DRIVERS_PATH=str(mesa / "lib/dri"), CUDA_VISIBLE_DEVICES="",
               no_proxy="127.0.0.1,localhost", NO_PROXY="127.0.0.1,localhost")
    command = [str(agent), "-I", "-B", "-c", AGENT_ENTRY, str(HARNESS), str(RUNTIME), str(scratch)]
    if BACKEND == "local":
        return command, env

    return sandbox_command(scratch, command, minimal=args.minimal_mounts), env


def sandbox_command(scratch, command, *, minimal):
    # Make the two venvs and their interpreter prefixes visible without mounting the project.
    mesa = RUNTIME / "mesa"
    jail = [str(mesa / "bin/bwrap"), "--die-with-parent", "--new-session", "--unshare-all",
            "--tmpfs", "/tmp", "--dir", "/var/tmp"]
    if minimal:
        # Nested GPU jobs can allow PID namespaces but reject new procfs/devpts
        # mounts. Expose only aggregate system data, never the host process tree.
        jail.extend(["--dir", "/proc", "--dir", "/dev", "--dir", "/dev/shm"])
        for path in ("/proc/cpuinfo", "/proc/meminfo", "/proc/stat"):
            jail.extend(["--ro-bind-try", path, path])
        for path in ("/dev/null", "/dev/zero", "/dev/urandom", "/dev/random"):
            jail.extend(["--dev-bind", path, path])
    else:
        jail.extend(["--proc", "/proc", "--dev", "/dev"])
    for path in ("/usr", "/bin", "/lib", "/lib64", "/etc/ld.so.cache", "/etc/fonts",
                 "/etc/passwd", "/etc/group", "/etc/nsswitch.conf", "/sys/devices/system/cpu"):
        jail.extend(["--ro-bind-try", path, path])
    roots = {HARNESS, RUNTIME / "agent", RUNTIME / "bpy", mesa}
    for tool in ("agent", "bpy"):
        roots.add((RUNTIME / tool / "bin/python").resolve().parents[1])
    for path in sorted(roots):
        if not path.is_relative_to("/usr") and path != Path("/"):
            jail.extend(["--ro-bind", str(path), str(path)])
    jail.extend(["--bind", str(scratch), str(scratch), "--chdir", str(scratch), "--"])
    return jail + command


def prepare_backend():
    if BACKEND == "docker":
        if not shutil.which("docker"):
            sys.exit("找不到 docker。请取消 VC_BACKEND=docker，使用默认启动方式。")
        return
    needed = [HARNESS / "run_agent.py", RUNTIME / "agent/bin/python", RUNTIME / "bpy/bin/python"]
    if BACKEND == "bwrap":
        needed.append(RUNTIME / "mesa/bin/bwrap")
    for path in needed:
        if not path.is_file():
            sys.exit(f"缺少 {path}。请确认 Video-Coder 路径，并在首次安装时取消 SKIP_INSTALL=1。")
    if BACKEND != "bwrap":
        return False
    # Select the mount layout once before starting vLLM. All workers reuse it.
    failures = []
    with TemporaryDirectory(dir="/tmp") as tmp:
        for minimal in (False, True):
            result = subprocess.run(sandbox_command(Path(tmp), ["/bin/true"], minimal=minimal),
                                    cwd=tmp, env={"PATH": "/usr/bin:/bin", "LC_ALL": "C"},
                                    capture_output=True, text=True)
            if result.returncode == 0:
                if minimal:
                    print("Bubblewrap 已启用精简挂载，保留进程和网络隔离。")
                return minimal
            detail = result.stderr.strip() or f"exit {result.returncode}"
            failures.append(("精简挂载" if minimal else "标准挂载") + "：" + detail)
            if not any(s in detail.lower() for s in ("mount proc", "mount devpts", "/proc", "/dev/pts")):
                break
    sys.exit("无法创建 Bubblewrap 沙箱，尚未加载模型。\n" + "\n".join(failures) +
             "\n未自动关闭沙箱。仅在已隔离的临时节点上可设置 VC_BACKEND=local，"
             "该模式会以当前用户身份直接执行模型生成的命令。")


def reconstruct(source, folder):
    frames = observations(source.video, CLIP)
    job = dict(task=TASK, agent={"step_limit": args.steps})
    name = "videocoder-" + uuid.uuid4().hex
    with TemporaryDirectory(dir="/tmp") as tmp:
        scratch = Path(tmp)
        command, env = agent_command(scratch, name, job)
        with ThreadingUnixStreamServer(str(scratch / "chat.sock"), VideoRequest) as server:
            server.daemon_threads = True
            server.frames, server.scene = frames, source.sample_id
            Thread(target=server.serve_forever, daemon=True).start()
            try:
                log_path = folder / "agent.log"
                with log_path.open("w") as log, subprocess.Popen(
                    command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
                    env=env, cwd=scratch, text=True, start_new_session=True,
                ) as proc:
                    try:
                        stdout, _ = proc.communicate(json.dumps(job), timeout=4800)
                    except (subprocess.TimeoutExpired, KeyboardInterrupt):
                        if BACKEND == "docker":
                            subprocess.run(["docker", "rm", "-f", name], capture_output=True)
                        if proc.poll() is None:
                            os.killpg(proc.pid, signal.SIGKILL)
                        raise
            finally:
                server.shutdown()
        if proc.returncode or not stdout.strip():
            reason = log_path.read_text(errors="replace").strip()[-700:]
            raise RuntimeError(f"{BACKEND} 启动失败 ({proc.returncode})，详见 {log_path}。{reason}")
        report = json.loads(stdout.strip().splitlines()[-1])
        write_json(folder / "agent.json", report)
        if not report.get("accepted") or not report.get("final_video"):
            raise RuntimeError(report.get("error") or report.get("execution") or report["exit_status"])
        final = scratch / "video_coder_final/final_run"
        for src, dest in [("main.py", "main.py"), ("output.mp4", "render.mp4")]:
            path = final / src
            if path.resolve() != path or not path.is_file():
                raise ValueError(f"Invalid sandbox output {src}")
            shutil.copyfile(path, folder / dest)


def metrics(src, render):
    # Local reconstruction diagnostics on all 96 frames at 256×144, not edit scores.
    a, b = _read(src), _read(render)
    mse = np.square(a.astype(np.float32) - b).mean(dtype=np.float64)
    luma = np.array([0.299, 0.587, 0.114], dtype=np.float32)
    ssim = fmean(structural_similarity(x, y, data_range=255) for x, y in zip(a @ luma, b @ luma))
    x, y = _activity(a), _activity(b)
    union = np.maximum(x, y).sum()
    return dict(psnr_db=float(10 * np.log10(255**2 / mse)) if mse else None, ssim_y=ssim,
                motion_iou=float(np.minimum(x, y).sum() / union) if union else None)


def process(source, row):
    folder = out / row["folder"]
    folder.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    try:
        reconstruct(source, folder)
        render = folder / "render.mp4"
        make_comparison(source.video, render, folder / "comparison.mp4", title=source.sample_id,
                        fps=24, frames=96, labels=("SOURCE", "VIDEO-CODER"))
        row = dict(row, status="done", **metrics(source.video, render))
    except Exception as exc:
        row = dict(row, status="failed", error=f"{type(exc).__name__}: {exc}"[:1200])
    row["seconds"] = round(time.monotonic() - start, 2)
    staged = folder / "result.json.tmp"
    write_json(staged, row)
    staged.replace(folder / "result.json")
    return row


def summarize(group):
    done = [r for r in group if r["status"] == "done"]
    stats = dict(total=len(group), done=len(done), failed=sum(r["status"] == "failed" for r in group),
                 success_rate=len(done) / len(group))
    for key in ("psnr_db", "ssim_y", "motion_iou", "seconds"):
        values = [r[key] for r in done if r[key] is not None]
        stats[key] = fmean(values) if values else None
        stats[key + "_n"] = len(values)
    return stats


def publish():
    summary = {"all": summarize(rows)}
    for split in sorted({r["split"] for r in rows}):
        summary[split] = summarize([r for r in rows if r["split"] == split])
    write_json(out / "summary.json", summary)
    write_json(out / "manifest.json", rows)
    html = [f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PhyCoVE · Video-Coder</title><style>
body{{margin:auto;padding:2vw;max-width:1340px;background:#101827;color:#eef2fa;font:16px/1.6 system-ui}}
article{{margin:24px 0;border-top:1px solid #44516b;overflow-wrap:anywhere}}
video{{display:block;width:100%;aspect-ratio:3;background:#090e16;margin:12px 0}}
a{{color:#66e2c4;margin-right:18px}}small{{color:#b6c7df}}</style>
<h1>PhyCoVE · Video-Coder　{summary['all']['done']} / {len(rows)}</h1>
<a href="summary.json">重建指标汇总</a><a href="manifest.json">逐片结果</a>"""]
    for row in rows:
        d = row["folder"]
        html.append(f'<article><h3>{d}</h3>')
        if row["status"] == "done":
            scores = "　".join(f"{k} {row[k]:.3f}" for k in ("psnr_db", "ssim_y", "motion_iou")
                               if row[k] is not None)
            html.append(f'<video controls muted loop playsinline preload="none" src="{d}/comparison.mp4"></video>'
                        f'<a href="{d}/render.mp4">重建片</a><a href="{d}/main.py" download>Blender 代码</a>'
                        f'<small>{scores}</small>')
        else:
            html.append(escape(row.get("error", "等待重建")))
        html.append("</article>")
    (out / "index.html").write_text("\n".join(html), encoding="utf-8")


args.benchmarks, args.include_ego_controls = ["phycove"], False
if args.data.name == "PhyCoVE":
    args.data = args.data.parent
selected = select(args)
rows, todo = [], {}
for i, source in enumerate(selected):
    folder = Path(source.split) / source.sample_id
    record = out / folder / "result.json"
    config = dict(model=MODEL, backend=BACKEND, image=IMAGE, clip=CLIP, steps=args.steps, source=str(source.video),
                  source_mtime_ns=source.video.stat().st_mtime_ns if source.video.is_file() else None)
    row = dict(split=source.split, folder=str(folder), status="pending", config=config)
    if not args.overwrite and record.exists():
        old = json.loads(record.read_text())
        if old["status"] == "done" and old.get("config") == config and all(
                (out / folder / f).is_file() for f in ("main.py", "render.mp4", "comparison.mp4")):
            row = old
    rows.append(row)
    if row["status"] == "pending":
        todo[i] = source
publish()
print(f"运行方式 {BACKEND}，{len(rows)} 段源视频，待处理 {len(todo)} 段。结果页 {out / 'index.html'}")
if todo:
    args.minimal_mounts = prepare_backend()
    devices = args.devices.split(",")
    cmd = [str(Path(sys.executable).parent / "vllm"), "serve", MODEL, "--served-model-name", "video-coder",
           "--host", "127.0.0.1", "--port", str(args.port), "--tensor-parallel-size", str(len(devices)),
           "--max-model-len", str(args.context), "--max-num-seqs", str(args.workers),
           "--enable-auto-tool-choice", "--tool-call-parser", "qwen3_coder", "--reasoning-parser", "qwen3",
           "--chat-template-content-format", "openai", "--enable-prefix-caching",
           "--limit-mm-per-prompt", json.dumps({"image": IMAGE_LIMIT, "video": 0})]
    with local_service(args, "video-coder", cmd, devices, args.port), ThreadPoolExecutor(args.workers) as pool:
        pending = {pool.submit(process, src, rows[i]): i for i, src in todo.items()}
        for n, future in enumerate(as_completed(pending), 1):
            i = pending[future]
            rows[i] = result = future.result()
            print(f"[{n}/{len(todo)}] {result['folder']} {result['status']} {result.get('error', '')[:300]}")
            publish()
sys.exit(int(any(r["status"] != "done" for r in rows)))
PY
