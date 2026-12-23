import csv
import json
import math

import pytest

from code2image.bench.draft_report import summarize


PLAN = dict(tasks=[dict(id="a", family="fall"), dict(id="b", family="roll")],
            modes=["flat", "gray", "depth"], seeds=[1, 2])


def _rows():
    for scene in ("a", "b"):
        for i, mode in enumerate(PLAN["modes"]):
            for seed in PLAN["seeds"]:
                yield dict(scene=scene, mode=mode, seed=seed, status="scored",
                           motion=(i + seed) / 8, appearance=(i == 2) / 2 if scene == "a" else .5,
                           quality=(2 - i if scene == "a" else i) / 2,
                           draft_preference=i / 2, cost_seconds=8 - i, flow_gain=i - 1)


def test_ranks_are_within_scene_with_ties_and_constant_exclusion(tmp_path):
    rows = list(_rows())
    rows[0]["video"] = "a,1.mp4"
    report = summarize(tmp_path, PLAN, rows[::-1])
    assert json.loads((tmp_path / "summary.json").read_text()) == report
    with (tmp_path / "scores.csv").open(newline="") as stream:
        saved = list(csv.DictReader(stream))
    assert len(saved) == report["planned"] == report["status"]["scored"] == 12
    assert saved[0]["family"] == "fall" and saved[0]["video"] == "a,1.mp4"
    assert report["modes"]["flat"]["motion"]["mean"] == 0.1875
    rho = report["spearman"]
    assert rho["motion_vs_quality"] == dict(valid_scenes=2, mean=0)
    assert rho["motion_vs_appearance"] == dict(valid_scenes=1, mean=pytest.approx(math.sqrt(.75)))
    assert rho["cost_seconds_vs_flow_gain"] == dict(valid_scenes=2, mean=-1)


def test_incomplete_seeds_per_metric_and_draft_scores_without_videos(tmp_path):
    rows = list(_rows())
    rows[0].update(status="missing", motion=None, quality=None, appearance=None)
    rows[-1].update(status="generated", motion=None, quality=None, appearance=None)
    rows[1]["motion"] = 1  # Partial scene must not affect the flat motion mean.
    report = summarize(tmp_path, PLAN, rows)
    assert report["status"] == dict(scored=10, generated=1, missing=1)
    assert report["modes"]["flat"]["motion"] == dict(
        observed=3, planned=4, coverage=.75, complete_scenes=1, mean=.1875)
    assert report["modes"]["depth"]["flow_loss"]["mean"] is None
    rho = report["spearman"]
    assert rho["motion_vs_quality"] == dict(valid_scenes=0, mean=None)
    assert rho["draft_preference_vs_flow_gain"] == dict(valid_scenes=2, mean=1)


def test_seed_averaging_precedes_ranking(tmp_path):
    rows = list(_rows())[:6]
    # Seed 1 has descending quality, seed 2 has a stronger ascending trend.
    for row, value in zip(rows, [.2, 0, .1, .5, 0, 1]):
        row["quality"] = value
    report = summarize(tmp_path, PLAN, rows)
    assert report["status"]["missing"] == 6
    assert report["spearman"]["motion_vs_quality"] == dict(valid_scenes=1, mean=1)


def test_empty_and_duplicate_rows(tmp_path):
    report = summarize(tmp_path, PLAN, [])
    assert report["status"]["missing"] == 12
    assert all(x["mean"] is None for x in report["spearman"].values())
    row = next(_rows())
    with pytest.raises(ValueError, match="Duplicate"):
        summarize(tmp_path, PLAN, [row, row])
