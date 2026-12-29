"""Focused batch scheduling with CPU substitutes and genuine child processes."""

import json
import sys
from copy import deepcopy
from types import SimpleNamespace

import pytest
from test_phycove_resident import ASSETS, PLANNING, TRACKING, assert_stopped, models  # noqa: F401
from test_phycove_video_edit_pipeline import PLAN, pilot  # noqa: F401

from code2image import runtime
from code2image.video_edit import batch, refine
from code2image.video_edit.__main__ import options, run
from code2image.video_edit.cache import Stage
from code2image.video_edit.pipeline import Pipeline, _code


def focused(devices, *flags):
    return options(
        [
            "run",
            "--workflow",
            "focused",
            "--stop-after",
            "render",
            "--devices",
            devices,
            "--qwen-devices",
            ",".join(devices.split(",")[:2]),
            *flags,
        ]
    )


@pytest.mark.parametrize("devices,starts", [("6", 3), ("4,7", 3), ("0,1,2,3,4,5,6,7", 4)])
def test_cold_starts_follow_gpu_layout_not_case_count(models, devices, starts):  # noqa: F811
    args = focused(devices)
    layout = batch.layout(args)
    if starts == 4:
        assert layout == batch.Layout("0,1", "2", ("3", "4"), ("5", "6", "7"))
        assert not list(layout.barriers())

    class Source:
        def __init__(self, i):
            self.cases = [SimpleNamespace(scene=str(i))]
            self.failed = False
            self.out = models / f"calls-{i}"

        def stages(self):
            for stage, module in [("observe", PLANNING), ("track", TRACKING), ("assets", ASSETS)]:
                self.workers.run_worker(
                    sys.executable,
                    module,
                    {"model": "test", "config": "test", "seed": 42, "out": self.out},
                    "unused",
                    cwd=models,
                )
                yield stage
            with self.workers.render_slot(args) as render_args:
                assert render_args.genesis_device == render_args.sam3d_device
                assert render_args.genesis_device in layout.render
                self.rendered = True

    sources = [Source(i) for i in range(8)]
    batch.generate(args, sources)
    launches = set()
    for p in sources:
        assert not p.failed and p.rendered and p.workers is None
        rows = [json.loads(line) for line in p.out.read_text().splitlines()]
        assert len(rows) == 3
        assert rows[0]["visible"] == layout.qwen
        assert rows[1]["visible"] == layout.sam
        assert rows[2]["visible"] in layout.assets
        launches.update(row["pid"] for row in rows)
    assert len(launches) == starts
    for pid in launches:
        assert_stopped(pid)


def test_flags_and_noncontiguous_overrides():
    args = focused("4,2,7,6,1,5", "--sam3-devices", "6", "--genesis-device", "2", "--sam3d-device", "5")
    plan = batch.layout(args)
    assert plan == batch.Layout("4,2", "6", ("5",), ("2",))
    assert list(plan.barriers()) == ["assets"]
    with pytest.raises(SystemExit):
        focused("0", "--scene-workers", "-1")
    with pytest.raises(SystemExit):
        focused("0", "--worker-mode", "isolated", "--scene-workers", "2")
    with pytest.raises(SystemExit):
        focused("0", "--split", "both", "--case", "not/qualified")


def test_added_objects_use_anonymous_local_tracks(pilot, monkeypatch):  # noqa: F811
    added = {
        "id": "curtain",
        "appearance": "hanging strips",
        "motion": "opens",
        "keyframe": 0,
        "bbox_2d": [360, 520, 450, 670],
    }
    plan = deepcopy(PLAN)
    plan["objects"].append(
        dict(plan["objects"][0], id="curtain", shape="mesh", evidence="strips lift as the ball passes")
    )
    pilot.replies = [dict(plan, additions=[added])]
    worker = runtime.run_worker
    requests = []

    def inspect(python, module, job, device, **kwargs):
        if module == TRACKING:
            if requests:
                assert job["added_ids"] == ["curtain"]
                assert job["previous"] == requests[0]["out"]
                assert (job["previous"] / "masks/ball/00095.png").exists()
                assert "secret_scene" not in str(job["previous"])
                assert job["frames"] == requests[0]["frames"]
            requests.append(job)
        worker(python, module, job, device, **kwargs)

    monkeypatch.setattr(runtime, "run_worker", inspect)
    flags = ["--workflow", "focused", "--stop-after", "scene"]
    assert pilot.cli(*flags) == 0
    assert len(requests) == 2 and not requests[0]["out"].exists()
    assert pilot.cli(*flags) == 0 and len(requests) == 2


def test_before_residency_cache_still_requires_matching_artifacts(tmp_path):
    config = {"code": "ca027c382fe29dd476abd8cff0e64b76bc0114f04d9d304fb04dc1d78252120e", "seed": 42}

    def stage(cfg):
        return Stage(tmp_path, tmp_path / "source", "observe", {}, cfg, ["inventory.json"])

    old = stage(config)
    with old.publish() as out:
        runtime.write_json(out / "inventory.json", {})
    current = dict(config, code=_code("planning.py", "../vlm_worker.py"))
    reused = stage(current)
    assert reused.hit() and reused.key == old.key
    assert not stage(dict(current, seed=99)).hit()
    (old.folder / "inventory.json").write_text("changed")
    assert not stage(current).hit()


def test_both_splits_release_models_then_refine_only_successes(tmp_path, monkeypatch):
    data = tmp_path / "bench"
    args = focused(
        "0,1,2,3,4,5",
        "--out",
        str(tmp_path / "out"),
        "--data",
        str(data),
        "--split",
        "both",
        "--stop-after",
        "refine",
        "--case",
        "simulation/common/drop",
        "--case",
        "simulation/error/drop",
        "--case",
        "real/common/drop",
    )
    for split, scenes in [("simulation", ["common", "error"]), ("real", ["common"])]:
        path = data if split == "simulation" else data / "real"
        path.mkdir(parents=True)
        (path / "clip.mp4").write_bytes(b"source")
        runtime.write_json(
            path / "benchmark_manifest.json",
            {
                "sources": [{"scene": s, "video": "clip.mp4"} for s in scenes],
                "edits": [
                    {
                        "scene": s,
                        "case_id": "drop",
                        "prompts": {"quantitative": {"en": "Test"}},
                        "edited_video": "target.mp4",
                    }
                    for s in scenes
                ],
            },
        )
    closed = []
    calls = []

    class Pool:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            closed.append(True)

    def draft(p):
        yield "observe"
        if p.cases[0].scene == "error":
            raise ValueError("bad scene")
        path = p.root / "drafts" / "common/drop.mp4"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"draft")
        p.published.extend(p.cases)

    def generate(_args, root, jobs):
        assert closed == [True] and len(jobs) == 2
        assert len({stage.key for stage, _ in jobs}) == 2
        assert all(stage.record["config"]["strength"] == 0.8 for stage, item in jobs)
        assert [stage.root.name for stage, _ in jobs] == ["simulation", "real"]
        calls.append(root)
        for stage, _ in jobs:
            with stage.publish() as out:
                for name in stage.outputs:
                    (out / name).write_bytes(b"generated")

    monkeypatch.setattr(batch, "ResidentPool", Pool)
    monkeypatch.setattr(Pipeline, "stages", draft)
    monkeypatch.setattr(refine, "_generate_from_drafts", generate)
    monkeypatch.setattr(refine.phycove_media, "check_clip", lambda path: None)
    monkeypatch.setattr(refine.phycove_render, "check_generated", lambda path: None)
    monkeypatch.setattr(refine.phycove_media, "compare", lambda panels, path: None)
    assert run(args) == 1
    assert calls == [args.out / "predicted"]
    assert run(args) == 1
    assert len(calls) == 1
    for split in ["simulation", "real"]:
        manifest = args.out / "predicted" / split / "manifest.jsonl"
        events = [json.loads(line) for line in manifest.read_text().splitlines()]
        assert [r["status"] for r in events] == ["complete", "cached"]
