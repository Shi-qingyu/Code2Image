"""Prepare the PhysCoder runtime and, for agent sessions, one vLLM server per batch."""

from contextlib import contextmanager
from http.client import HTTPException
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
from tempfile import TemporaryDirectory
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request

from ..runtime import open_service_url, worker_environment
from .inference import local_service
from .physcoder_video import PHYS


class ServiceError(RuntimeError):
    """Shared configuration or connectivity failure, independent of the clip."""


def endpoint(base, model, key):
    """Check reachability without sending frames or generating tokens."""
    parsed = urlsplit(base)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ServiceError("PHYSCODER_VLLM_URL 需要完整的 HTTP(S) 服务地址")
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    try:
        req = Request(base.rstrip("/") + "/v1/models", headers=headers)
        with open_service_url(req, timeout=8) as response:
            listing = json.load(response)
    except HTTPError as exc:
        # Some gateways expose only messages.
        if exc.code in (404, 405, 501):
            return
        raise ServiceError(f"PhysCoder {base} 返回 HTTP {exc.code}，请检查服务地址和 API key") from exc
    except (OSError, HTTPException) as exc:
        raise ServiceError(f"PhysCoder 无法连接 {base} ({exc})。请确认服务已启动，"
                           "127.0.0.1 只指向当前运行环境。") from exc
    except ValueError:
        return
    if isinstance(listing, dict) and isinstance(listing.get("data"), list):
        ids = [item["id"] for item in listing["data"] if isinstance(item, dict) and "id" in item]
        if ids and model not in ids:
            raise ServiceError(f"PhysCoder 服务未提供 {model}，当前模型为 {ids[:8]}")


def physcoder_runtime(args, agent):
    python = shlex.split(args.physcoder_python)
    if not python or not shutil.which(python[0]):
        raise ServiceError("找不到 PhysCoder 的 Python 启动命令，请设置 PHYSCODER_PYTHON")
    code = "import physcoder, mujoco, nvdiffrast.torch, coacd, open3d"
    if agent:
        code += """
import sys
sys.path.insert(0, '..')
from tools.agents.claude_code import find_claude
from tools.agents.jail import available
find_claude()
if not available():
    sys.exit('PhysCoder agent requires bubblewrap (bwrap)')
"""
    result = subprocess.run([*python, "-c", code], cwd=PHYS / "workspace", text=True,
                            env=worker_environment(python[0], args.device),
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if result.returncode:
        raise ServiceError("PhysCoder 环境不可用。安装方法见 video2code/PhysCoder/README.md，"
                           f"已有环境可用 --physcoder-python 指定。\n{result.stdout.strip()[-800:]}")


@contextmanager
def local_physcoder(args):
    """Run the checkout's own vLLM launch recipe once and keep its key out of logs."""
    binary = args.physcoder_vllm or str(Path.home() / "venv-vllm/bin/vllm")
    binary = shutil.which(binary) or (None if args.physcoder_vllm else shutil.which("vllm"))
    if not binary:
        raise ServiceError("找不到 PhysCoder 的 vLLM。请指定 --physcoder-vllm，或配置已有服务的 "
                           "PHYSCODER_VLLM_URL 和 PHYSCODER_VLLM_KEY。A0 模式可用 --physcoder-mode baseline。")
    if args.physcoder_model != "qwen3.8-flash-next":
        raise ServiceError("自定义 PhysCoder 模型需要设置 PHYSCODER_VLLM_URL 和 PHYSCODER_VLLM_KEY")
    devices = [d.strip() for d in args.physcoder_server_devices.split(",") if d.strip()]
    if len(set(devices)) != 2 or len(devices) != 2:
        raise ServiceError("PhysCoder 的 serve_qwen.sh 使用两张卡，请设置 --physcoder-server-devices")
    # The first line is an export statement. Read it as data, never shell code.
    wrapper = r'''
set -eo pipefail
bash "$1" "$2" | {
    IFS= read -r line
    (umask 077 && printf '%s\n' "$line" > "$3")
    cat
}
'''
    with TemporaryDirectory() as tmp:
        secret = Path(tmp) / "server.env"
        command = ["bash", "-c", wrapper, "physcoder", str(PHYS / "serve_qwen.sh"),
                   str(args.physcoder_port), str(secret)]
        env = {"PATH": str(Path(binary).absolute().parent) + os.pathsep + os.environ["PATH"]}
        with local_service(args, "physcoder-vllm", command, devices, args.physcoder_port,
                           env_overrides=env) as url:
            fields = dict(word.split("=", 1) for word in secret.read_text().split() if "=" in word)
            secret.unlink()
            key = fields.get("PHYSCODER_VLLM_KEY")
            if fields.get("PHYSCODER_VLLM_URL") != url or not key:
                raise ServiceError("未能读取 serve_qwen.sh 输出的服务地址和密钥")
            yield {"PHYSCODER_VLLM_URL": url, "PHYSCODER_VLLM_KEY": key}


@contextmanager
def physcoder_service(args, need_render, need_fit):
    """A0 and replaying a saved submission need no agent server."""
    if not need_render:
        yield {}
        return
    agent = need_fit and args.physcoder_mode == "agent"
    physcoder_runtime(args, agent)
    if not agent:
        yield {}
        return
    url, key = os.getenv("PHYSCODER_VLLM_URL"), os.getenv("PHYSCODER_VLLM_KEY")
    if url or key:
        if not url or not key:
            raise ServiceError("使用已有 PhysCoder 服务时，需同时设置 PHYSCODER_VLLM_URL 和 PHYSCODER_VLLM_KEY")
        endpoint(url, args.physcoder_model, key)
        yield {"PHYSCODER_VLLM_URL": url, "PHYSCODER_VLLM_KEY": key}
    else:
        with local_physcoder(args) as auth:
            yield auth
