"""End-to-end tests use temporary videos, never a real H3 service."""

import csv
import json
from pathlib import Path
import shutil

import numpy as np
import pytest

from code2image.bench import draft_flow, draft_pilot, draft_render, draft_world, h3


def test_pilot_controls_and_counts(tmp_path):
    draft_pilot.main(["plan", "--suite", "pilot", "--out", str(tmp_path)])
    plan = json.loads((tmp_path / "plan.json").read_text())
    assert len(plan["tasks"]) == 20 and len({t["id"] for t in plan["tasks"]}) == 20
    assert plan["modes"] == list(draft_render.PILOT)
    assert plan["target"] == "cycles" and plan["seeds"] == [42, 43, 44]
    groups = {}
    requests = (tmp_path / "requests.jsonl").read_text().splitlines()
    for row in map(json.loads, requests):
        req = row["request"]
        ref, = req.pop("conditions")
        assert ref["uri"].endswith(f"/{row['scene']}/{row['mode']}.mp4")
        assert req["task"] == "ref2va"
        key = row["scene"], req["seed"]
        assert groups.setdefault(key, req) == req
    assert len(groups) == 60 and len(requests) == 360
    assert not (tmp_path / "cases").exists()
    with pytest.raises(ValueError, match="existing plan"):
        draft_pilot.main(["plan", "--out", str(tmp_path)])


def test_genesis_recordings_and_programs(tmp_path):
    for t in draft_world.tasks():
        scene, cached = draft_world._setup(t)
        if not cached:
            assert scene["program"]["bodies"].keys() == {o["id"] for o in scene["objects"]}
            continue
        world = draft_world.build(t, tmp_path, 256, None, "cpu")
        assert world["frames"] == 96 and world["fps"] == 24
        assert world["id"] in ("drop", "collision")
        assert world["contacts"] and world["source"] == "recorded-genesis"
        assert world["K"][0][2] == 127.5
        for o in world["objects"]:
            assert np.allclose(o["positions"][0], o["position"], atol=1e-6)


def test_smoke_protocol_resume_and_integrity(tmp_path, monkeypatch):
    base = ["--out", str(tmp_path)]
    args = ["prepare", *base, "--limit", "1", "--width", "160", "--modes", "flat", "depth"]
    draft_pilot.main(args)
    case = tmp_path / "cases/drop"
    audit = json.loads((case / "alignment.json").read_text())
    assert all(o["ball"]["mean_contrast_fraction"] > .85 for o in audit.values())
    assert json.loads((tmp_path / "summary.json").read_text())["status"]["missing"] == 2
    calls = []

    def dummy(url, *, reference, output, **params):
        assert url == "http://unused" and params["seed"] == 42
        calls.append(reference.name)
        shutil.copy(reference, output)

    monkeypatch.setattr(h3, "generate", dummy)
    for _ in range(2):
        draft_pilot.main(["generate", *base, "--ref2va-url", "http://unused"])
    assert calls == ["flat.mp4", "depth.mp4"]
    sheet = tmp_path / "blind/ratings.csv"
    with sheet.open() as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        if row["kind"] == "output":
            row.update(appearance="0.25", quality="0.8")
        else:
            row.update(draft_preference="0.7")
    with sheet.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    draft_pilot.main(["report", *base])
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["status"]["scored"] == 2
    assert summary["modes"]["flat"]["quality"]["mean"] == .8
    assert summary["modes"]["depth"]["draft_preference"]["mean"] == .7
    assert summary["modes"]["flat"]["motion"]["mean"] > .98

    class TestBackend:
        model_id = "test"
        convention = "flow"

        def encode_target(self, path):
            return np.zeros((2, 2), np.float32)

        def predict(self, z_t, *, prompt, **kwargs):
            assert prompt.startswith(h3.REFERENCE_PREFIX)
            return z_t

    monkeypatch.setattr(draft_flow, "load_backend", lambda name: TestBackend())
    cmd = ["flow", *base, "--flow-backend", "test:backend", "--target-dir", str(tmp_path)]
    shutil.copy(case / "depth.mp4", tmp_path / "drop.mp4")
    with pytest.raises(ValueError, match="own target"):
        draft_pilot.main(cmd)
    draft_render.render(case, "textured", blender=None, samples=1, three_dir=None)
    shutil.copy(case / "textured.mp4", tmp_path / "drop.mp4")
    draft_pilot.main(cmd)
    result = json.loads((case / "flow.json").read_text())
    assert result["baseline"] == "static" and set(result["summary"]) == {"flat", "depth", "static"}
    assert result["summary"]["flat"]["gain"] == 0.
    with (case / "world.json").open("a") as f:
        f.write(" ")
    with pytest.raises(ValueError, match="changed"):
        draft_pilot.main(args)


def test_three_projection_if_installed(tmp_path):
    prefix = Path("outputs/draft_renderability/tools")
    if not (prefix / "node_modules/three").is_dir():
        pytest.skip("Install Three.js and resvg for the optional renderer")
    from code2image.bench.draft_metrics import measure

    world = draft_world.build(list(draft_world.tasks())[1], tmp_path, 256, None, "cpu")
    draft_render.render(tmp_path, "three", blender=None, samples=1, three_dir=prefix)
    result = measure(world, tmp_path / "three.mp4")
    assert result["coverage"] == 1 and result["center_error_px"] < 1


def test_fastest_roll_stays_in_frame():
    for task in draft_world.tasks():
        if task["family"] != "roll":
            continue
        scene, _ = draft_world._setup(task)
        velocity = scene["program"]["bodies"]["ball"]["velocity"]
        ball = scene["objects"][1]
        t = np.arange(scene["frames"]) / scene["fps"]
        ball["positions"] = np.array(ball["position"]) + t[:, None] * velocity
        center, radius = draft_world.project(scene, ball)
        assert np.all(center[:, 0] - radius > 0)
        assert np.all(center[:, 0] + radius < scene["width"])


def test_flow_rows_keep_distinct_seeds_and_reject_mixed_protocols(tmp_path, monkeypatch):
    case = tmp_path / "cases/drop"
    case.mkdir(parents=True)
    target = case / "target.mp4"
    target.write_bytes(b"test target")
    plan = dict(tasks=[dict(id="drop", prompt="drop")], reference_prefix="ref ",
                seeds=[42, 43], modes=["flat"])
    config = dict(seeds=plan["seeds"], sigmas=[.1, .5], baseline="static")
    (tmp_path / "flow_plan.json").write_text(json.dumps(config))
    samples = [dict(seed=seed, sigma=sigma, scores={"flat": dict(loss=seed, gain=sigma)})
               for seed in plan["seeds"] for sigma in config["sigmas"]]
    result = dict(protocol=config, samples=samples, target=str(target),
                  target_sha256=draft_render.digest(target), prompt="ref drop", drafts={"flat": "digest"})
    (case / "flow.json").write_text(json.dumps(result))
    monkeypatch.setattr(draft_render, "checked", lambda *_: {"sha256": "digest"})
    rows = draft_pilot._flow_scores(tmp_path, plan)
    assert rows["drop", "flat", 42] == dict(flow_loss=42, flow_gain=.3)
    assert rows["drop", "flat", 43] == dict(flow_loss=43, flow_gain=.3)
    config["baseline"] = None
    (tmp_path / "flow_plan.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="Stale flow result"):
        draft_pilot._flow_scores(tmp_path, plan)
