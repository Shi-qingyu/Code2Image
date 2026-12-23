"""Keep model subprocesses isolated from the launcher's Python and PyTorch builds."""

import json
import os
from pathlib import Path
import shutil
import subprocess
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, build_opener, urlopen


_loopback_opener = build_opener(ProxyHandler({}))


def open_service_url(request, *, timeout):
    """Keep local model traffic on this host even when the shell sets HTTP_PROXY."""
    url = request.full_url if isinstance(request, Request) else request
    if urlsplit(url).hostname in {"127.0.0.1", "localhost", "::1"}:
        return _loopback_opener.open(request, timeout=timeout)
    return urlopen(request, timeout=timeout)


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def worker_environment(executable, devices):
    env = os.environ.copy()
    # The local model servers and SAM workers never need the remote coding key.
    env.pop("OPENAI_API_KEY", None)
    env.pop("CODE2IMAGE_API_KEY", None)
    env.pop("CODEX_API", None)
    if devices is not None:
        env["CUDA_VISIBLE_DEVICES"] = devices
    # Containers may put a different PyTorch ahead of a wheel's RUNPATH.
    # Keep CUDA driver and other library paths intact.
    if "LD_LIBRARY_PATH" in env:
        env["LD_LIBRARY_PATH"] = os.pathsep.join(
            p for p in env["LD_LIBRARY_PATH"].split(os.pathsep) if not Path(p).match("torch/lib"))
    # SGLang calls ffmpeg and ffprobe by name, and SAM 3D may need its own nvcc.
    if binary := shutil.which(str(executable)):
        folder = Path(binary).absolute().parent
        env["PATH"] = os.pathsep.join([str(folder), env.get("PATH", "")])
    return env


def run_worker(python, module, job, device, cwd=Path(__file__).resolve().parents[1]):
    """Launch a model worker without losing the virtualenv interpreter symlink."""
    executable = Path(shutil.which(str(python)) or python).expanduser().absolute()
    env = worker_environment(str(executable), device)
    env.update(PYTHONPATH=str(Path(__file__).resolve().parents[1]),
               GRADIO_ANALYTICS_ENABLED="False", MPLBACKEND="Agg")
    subprocess.run([str(executable), "-u", "-m", f"code2image.{module}"],
                   input=json.dumps(job, default=str), text=True, cwd=cwd, env=env, check=True)
