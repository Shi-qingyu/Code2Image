"""Keep model subprocesses isolated from the launcher's Python and PyTorch builds."""

import os
from pathlib import Path
import shutil


def worker_environment(executable, devices):
    env = os.environ.copy()
    # The local model servers and SAM workers never need the remote coding key.
    env.pop("OPENAI_API_KEY", None)
    env.pop("CODE2IMAGE_API_KEY", None)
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
