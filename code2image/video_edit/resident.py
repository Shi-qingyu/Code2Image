"""Reuse one isolated inference process per model and CUDA reservation."""

import json
import os
import shutil
import subprocess
from collections import Counter
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from threading import Condition

from .. import runtime

_ROOT = Path(__file__).resolve().parents[2]
_MODULES = {"video_edit.planning", "video_edit.tracking", "video_edit.assets"}


def _devices(visible):
    if visible is None:
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "*")
    return frozenset(d.strip() for d in str(visible).split(",") if d.strip() not in ("", "-1"))


def _overlap(a, b):
    return bool(a and b and ("*" in a or "*" in b or not a.isdisjoint(b)))


@dataclass(frozen=True)
class _Key:
    module: str
    executable: Path
    cwd: Path
    visible: str | None
    checkpoint: str
    backend: str


class _Worker:
    """One request at a time on private pipes, leaving stdout/stderr for model logs."""

    def __init__(self, key):
        env = runtime.worker_environment(str(key.executable), key.visible)
        env.update(PYTHONPATH=str(_ROOT), GRADIO_ANALYTICS_ENABLED="False", MPLBACKEND="Agg")
        read_job, send_job = os.pipe()
        read_reply, send_reply = os.pipe()
        self.requests = os.fdopen(send_job, "wb")
        self.responses = os.fdopen(read_reply, "rb")
        try:
            self.process = subprocess.Popen(
                [
                    str(key.executable),
                    "-u",
                    "-m",
                    "code2image.video_edit.resident_worker",
                    key.module,
                    str(read_job),
                    str(send_reply),
                ],
                cwd=key.cwd,
                env=env,
                stdin=subprocess.DEVNULL,
                pass_fds=(read_job, send_reply),
            )
        except BaseException:
            self.requests.close()
            self.responses.close()
            raise
        finally:
            os.close(read_job)
            os.close(send_reply)
        self.module = key.module
        print(
            f"[resident] started {key.module} pid={self.process.pid} devices={key.visible}", flush=True
        )

    def run(self, job):
        try:
            self.requests.write(json.dumps(job, default=str).encode() + b"\n")
            self.requests.flush()
            reply = self.responses.readline()
        except OSError as exc:
            raise RuntimeError(f"{self.module} worker connection failed: {exc}") from exc
        if not reply:
            status = self.process.poll()
            raise RuntimeError(f"{self.module} worker exited without replying (status={status})")
        result = json.loads(reply)
        if not result.get("ok"):
            raise RuntimeError(f"{self.module}: {result['error']}")

    def close(self, *, abort=False):
        try:
            if self.process.poll() is None and not abort:
                with suppress(OSError, subprocess.TimeoutExpired):
                    self.requests.write(b"null\n")
                    self.requests.flush()
                    self.process.wait(timeout=10)
            if self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
        finally:
            self.responses.close()
            with suppress(OSError):
                self.requests.close()


class ResidentPool:
    """Serialize overlapping GPU work while allowing disjoint workers to run in parallel."""

    def __init__(self):
        self._condition = Condition()
        self._active = {}
        self._idle = {}
        self._closed = False
        self._starts = Counter()
        self._jobs = Counter()

    @contextmanager
    def _reserve(self, device, key=None):
        devices = _devices(device)
        token = object()
        with self._condition:
            self._condition.wait_for(
                lambda: (
                    self._closed
                    or all(
                        not _overlap(devices, held) and (key is None or key != owner)
                        for held, owner in self._active.values()
                    )
                )
            )
            if self._closed:
                raise RuntimeError("Resident pool has closed")
            stale = [k for k in self._idle if k != key and _overlap(devices, _devices(k.visible))]
            # A multi-GPU worker must release *all* its GPUs before a new owner can use any.
            retiring = devices.union(*(_devices(k.visible) for k in stale))
            self._active[token] = retiring, key
            workers = [self._idle.pop(k) for k in stale]
        try:
            for worker in workers:
                worker.close()
            if retiring != devices:
                with self._condition:
                    self._active[token] = devices, key
                    self._condition.notify_all()
            yield
        finally:
            with self._condition:
                del self._active[token]
                self._condition.notify_all()

    def exclusive(self, device):
        """Evict overlapping models and reserve the GPUs for a transient simulation or render."""
        return self._reserve(device)

    def run_worker(self, python, module, job, device, cwd=_ROOT):
        if module not in _MODULES:
            raise ValueError(f"Unsupported resident module {module}")
        # Preserve interpreter symlinks for virtualenv discovery.
        executable = Path(shutil.which(str(python)) or python).expanduser().absolute()
        visible = os.environ.get("CUDA_VISIBLE_DEVICES") if device is None else str(device)
        checkpoint = job["config" if module == "video_edit.assets" else "model"]
        key = _Key(
            module,
            executable,
            Path(cwd).absolute(),
            visible,
            str(checkpoint),
            str(job.get("device", "")),
        )
        with self._reserve(visible, key):
            with self._condition:
                worker = self._idle.pop(key, None)
            if worker is not None and worker.process.poll() is not None:
                worker.close()
                worker = None
            if worker is None:
                worker = _Worker(key)
                with self._condition:
                    self._starts[module] += 1
            try:
                worker.run(job)
            except BaseException:
                # Surface the original failure, never replay a partially written job.
                worker.close(abort=True)
                raise
            with self._condition:
                self._jobs[module] += 1
                self._idle[key] = worker

    def close(self):
        """Wait for in-flight work, then relinquish every GPU before refinement."""
        with self._condition:
            self._closed = True
            self._condition.notify_all()
            self._condition.wait_for(lambda: not self._active)
            workers, self._idle = self._idle, {}
        if workers:
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(max_workers=len(workers)) as executor:
                list(executor.map(_Worker.close, workers.values()))
        for module, starts in sorted(self._starts.items()):
            print(f"[resident] {module} starts={starts} completed={self._jobs[module]}", flush=True)
        self._starts.clear()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
