"""Recorded Genesis worlds can be checked on a host without a simulation backend."""
import json

import numpy as np
import pytest

from code2image.bench import draft_complex, draft_metrics, draft_pilot, draft_world


def test_complex_plan_is_paired_and_small(tmp_path):
    draft_pilot.main(["plan", "--suite", "complex", "--out", str(tmp_path)])
    plan = json.loads((tmp_path / "plan.json").read_text())
    assert plan["seeds"] == [42] and plan["target"] == "cycles"
    assert len(plan["modes"]) == 6 and plan["fixture_sha256"]
    requests = [json.loads(row) for row in (tmp_path / "requests.jsonl").read_text().splitlines()]
    assert len(requests) == 18
    by_scene = {}
    for item in requests:
        request = item["request"]
        assert request.pop("conditions")[0]["uri"].endswith("/" + item["mode"] + ".mp4")
        assert by_scene.setdefault(item["scene"], request) == request
    assert by_scene.keys() == draft_complex.ACTIONS.keys()
    with pytest.raises(ValueError, match="six pilot modes"):
        draft_pilot.make_plan(draft_pilot.options(["plan", "--suite", "complex", "--modes", "gray"]))


@pytest.mark.parametrize("task", list(draft_complex.tasks()), ids=list(draft_complex.ACTIONS))
def test_complex_motion_and_causal_order(task, tmp_path):
    world = draft_world.build(task, tmp_path, 256, None, "cpu")
    assert world["source"] == "recorded-genesis"
    assert world["id"] == task["id"]
    events = {m["name"]: m["time"] for m in world["milestones"]}
    assert list(events.values()) == sorted(events.values())
    assert 0 < min(events.values()) <= max(events.values()) < 4
    if world["id"] == "domino":
        assert events["impact"] < events["first_tip"] < events["last_tip"]
        assert len(events) == 9
    elif world["id"] == "occlusion":
        assert events["hidden"] < events["revealed"] < events["impact"]
        assert np.sum(np.array(world["visibility"]["ball"]) == 0) >= 4
    else:
        assert events["impact"] < events["cap_fall"]
    world["contacts"] = []
    with pytest.raises(ValueError, match="no contact"):
        draft_complex.annotate(world)


def test_visible_samples_only(monkeypatch):
    world = dict(frames=3, fps=24, width=1024, height=576,
                 K=[[100, 0, 511.5], [0, 100, 287.5], [0, 0, 1]], view=np.eye(4),
                 tracked={"cap": "blue"}, visibility={"cap": [1., .4, 0.]},
                 objects=[dict(id="cap", shape="box", size=[.2]*3, positions=[[0, 0, 1]]*3)])
    tracks = np.full((3, 2, 4), np.nan)
    tracks[0, 1] = [512, 288, 10, 0]
    monkeypatch.setattr(draft_metrics.ball_pair_audit, "_read", lambda _: (24, tracks))
    result = draft_metrics.measure(world, None)
    assert result["motion"] == result["coverage"] == result["visible_samples"] == 1
    world["visibility"]["cap"][-1] = 1.
    assert draft_metrics.measure(world, None)["motion"] == .5


def test_complex_report_with_encoded_drafts_as_test_doubles(tmp_path, monkeypatch):
    import csv
    import shutil

    args = ["--out", str(tmp_path)]
    draft_pilot.main(["prepare", *args, "--suite", "complex", "--width", "192", "--target", "none",
                      "--modes", "flat"])
    assert not list(tmp_path.glob("cases/*/42/*.mp4"))

    def replay(_url, *, reference, output, **_):
        shutil.copyfile(reference, output)

    monkeypatch.setattr(draft_pilot.h3, "generate", replay)
    draft_pilot.main(["generate", *args, "--ref2va-url", "http://unused"])
    with (tmp_path / "scores.csv").open() as f:
        rows = {row["scene"]: row for row in csv.DictReader(f)}
    assert len(rows) == 3 and all(row["status"] == "scored" for row in rows.values())
    assert int(rows["occlusion"]["visible_samples"]) < 2*96
    for name in ("hidden", "revealed", "impact"):
        assert abs(float(rows["occlusion"][f"event_{name}_delta_s"])) <= 2/24
    assert rows["domino"]["event_last_tip_s"] == ""
    assert abs(float(rows["tower"]["event_cap_fall_delta_s"])) <= 2/24
