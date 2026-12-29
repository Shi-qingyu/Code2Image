"""Exercise the real launcher and IPC with CPU substitutes for the three models."""

import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

import pytest

from code2image.video_edit import resident, resident_worker

PLANNING = "video_edit.planning"
TRACKING = "video_edit.tracking"
ASSETS = "video_edit.assets"


@pytest.fixture
def models(tmp_path, monkeypatch):
    package = tmp_path / "code2image"
    video = package / "video_edit"
    video.mkdir(parents=True)
    (package / "__init__.py").touch()
    (video / "__init__.py").touch()
    (video / "resident_worker.py").write_text(Path(resident_worker.__file__).read_text())
    (tmp_path / "torch.py").write_text("""
from contextlib import nullcontext as inference_mode
from types import SimpleNamespace
cuda = SimpleNamespace(is_available=lambda: True)
threads = seed = None
def set_num_threads(n):
    global threads
    threads = n
def manual_seed(n):
    global seed
    seed = n
""")
    (package / "vlm_worker.py").write_text("""
import json, os, time, torch
from pathlib import Path

def load_local(model):
    # Simulate native logging that must never be treated as an IPC response.
    os.write(1, b'{"ok":false,"error":"unrelated log"}\\n')
    return {"model": model, "calls": 0}

def invoke(job, loaded):
    loaded["calls"] += 1
    info = dict(loaded, pid=os.getpid(), visible=os.getenv("CUDA_VISIBLE_DEVICES"),
                exposed=any(k in os.environ for k in ("CODEX_API", "CODE2IMAGE_API_KEY", "OPENAI_API_KEY")),
                seed=torch.seed, threads=torch.threads)
    with Path(job["out"]).open("a") as file:
        print(json.dumps(info), file=file)
    if job.get("fail") == "error":
        raise ValueError("bad input")
    if job.get("fail") == "exit":
        os._exit(13)
    if "wait_for" in job:
        deadline = time.monotonic() + 10
        while not Path(job["wait_for"]).exists():
            if time.monotonic() > deadline:
                raise TimeoutError("test gate never opened")
            time.sleep(.01)
""")
    (video / "planning.py").write_text("from ..vlm_worker import invoke as run\n")
    (video / "tracking.py").write_text("""
from ..vlm_worker import invoke, load_local
def load_model(job):
    return load_local(job["model"])
def run(job, model):
    invoke(job, model)
""")
    (video / "assets.py").write_text("""
from ..vlm_worker import invoke, load_local as load_model
def reconstruct(job, model):
    invoke(job, model)
""")
    monkeypatch.setattr(resident, "_ROOT", tmp_path)
    for name in ("CODEX_API", "CODE2IMAGE_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.setenv(name, "worker-must-not-inherit")
    return tmp_path


def invoke(root, pool, module=PLANNING, device="0,1", *, name="scene", model="default", **options):
    path = root / name
    job = {"out": path, "seed": 42, **options}
    job["config" if module == ASSETS else "model"] = model
    pool.run_worker(sys.executable, module, job, device, cwd=root)
    return json.loads(path.read_text().splitlines()[-1])


def wait_for_start(path):
    deadline = time.monotonic() + 5
    while not path.is_file() or not path.stat().st_size:
        if time.monotonic() > deadline:
            pytest.fail("worker did not start")
        time.sleep(0.01)


def assert_stopped(pid):
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


@pytest.mark.parametrize("module", [PLANNING, TRACKING, ASSETS])
def test_resident_reuses_only_weights_and_shuts_down(models, module):
    with resident.ResidentPool() as pool:
        first = invoke(models, pool, module, seed=1)
        second = invoke(models, pool, module, seed=2)
        assert first["pid"] == second["pid"] and second["calls"] == 2
        assert not first["exposed"] and first["visible"] == "0,1"
        if module != ASSETS:
            assert first["threads"] == 2 and (first["seed"], second["seed"]) == (1, 2)
        replaced = invoke(models, pool, module, model="different")
        assert replaced["model"] == "different" and replaced["calls"] == 1
        assert_stopped(first["pid"])
    assert_stopped(replaced["pid"])
    pool.close()
    with pytest.raises(RuntimeError, match="closed"):
        invoke(models, pool, module)


@pytest.mark.parametrize(
    ("fail", "reason"), [("error", "ValueError: bad input"), ("exit", "without replying")]
)
def test_failure_discards_worker_without_replaying_job(models, fail, reason):
    with resident.ResidentPool() as pool:
        with pytest.raises(RuntimeError, match=reason):
            invoke(models, pool, fail=fail)
        assert_stopped(json.loads((models / "scene").read_text())["pid"])
        assert invoke(models, pool)["calls"] == 1


def test_overlap_waits_disjoint_worker_progresses_and_survives_exclusive(models):
    acquired = Event()
    waiting = Event()

    def transient():
        waiting.set()
        with pool.exclusive("1"):
            acquired.set()

    gate = models / "gate"
    with resident.ResidentPool() as pool, ThreadPoolExecutor(max_workers=3) as threads:
        first = threads.submit(invoke, models, pool, wait_for=gate)
        wait_for_start(models / "scene")
        second = threads.submit(transient)
        try:
            assert waiting.wait(2)
            third = threads.submit(invoke, models, pool, TRACKING, "2", name="other")
            other = third.result(timeout=5)
            assert not acquired.is_set()
        finally:
            gate.touch()
        second.result(timeout=5)
        assert acquired.is_set()
        assert_stopped(first.result()["pid"])
        assert invoke(models, pool, TRACKING, "2")["pid"] == other["pid"]
        invoke(models, pool, ASSETS, "2")
        assert_stopped(other["pid"])


def test_worker_exits_if_parent_disappears_during_inference(models):
    read_job, write_job = os.pipe()
    read_reply, write_reply = os.pipe()
    output = models / "started"
    worker = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "code2image.video_edit.resident_worker",
            ASSETS,
            str(read_job),
            str(write_reply),
        ],
        cwd=models,
        pass_fds=(read_job, write_reply),
    )
    os.close(read_job)
    os.close(write_reply)
    try:
        with os.fdopen(write_job, "wb") as parent:
            job = {"config": "a", "out": str(output), "wait_for": str(models / "never")}
            parent.write(json.dumps(job).encode() + b"\n")
            parent.flush()
            wait_for_start(output)
        assert worker.wait(timeout=3) == 1
    finally:
        os.close(read_reply)
        if worker.poll() is None:
            worker.kill()
            worker.wait()
