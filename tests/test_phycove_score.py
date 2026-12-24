"""Driver and reporting contracts, with no GPU, external API or video decoder."""

import json
from pathlib import Path

import pytest

from code2image.bench import phycove_score as score
from code2image.bench import phycove_score_judge as judge
from code2image.bench import phycove_score_worker as worker


def make_args(tmp_path, *options):
    return score.options(["--input", str(tmp_path / "clips"), "--data", str(tmp_path / "data"),
                          "--out", str(tmp_path / "results"), "--subset", "simulation",
                          "--devices", "0,1", *options])


def fixture_case(args):
    meta = dict(id="ball/edit", scene="ball", case_id="edit", interaction_category="rigid_rigid",
                applies_from_frame=49, application_time_sec=2, frames=96, fps="24/1",
                edit_dsl="DELETE football", prompt_quantitative_en="Delete the ball at frame 49.",
                source_file_name="src.mp4", file_name="gt.mp4")
    args.data.mkdir()
    (args.data / "metadata.jsonl").write_text(json.dumps(meta) + "\n")
    (args.data / "src.mp4").write_bytes(b"source")
    (args.data / "gt.mp4").write_bytes(b"target")
    folder = args.input / "simulation/ball/edit"
    folder.mkdir(parents=True)
    (folder / "comparison.mp4").write_bytes(b"must not be scored")
    (folder / "edited.mp4").write_bytes(b"edited")
    return folder


def test_inventory_routes_pc_and_ea_and_reuses_completed_axes(tmp_path, monkeypatch):
    args = make_args(tmp_path)
    folder = fixture_case(args)
    versions = {"pc": "p", "ea": "e"}
    row = score.plan(args, score.select(args)[0], versions)
    assert row["onset"] == 48 and row["candidate"] == str(folder / "edited.mp4")
    assert row["pending"] == ["pc", "ea"]
    monkeypatch.setattr(worker, "decode", lambda ffmpeg, path: Path(path).read_bytes())

    class Fake:
        def score(self, axis, source, target, candidate, instruction, onset):
            assert candidate == b"edited" and onset == 48
            if axis == "pc":
                assert (source, target, instruction) == (None, None, "")
                return {"score": 4}
            assert (source, target) == (b"source", b"target") and "49" in instruction
            return {"score": 5}

    worker.score_case(row, dict(out=args.out, ffmpeg="fake", retries=0), Fake())
    assert score.collect(args, row, {})["joint"] == 1
    assert not score.plan(args, score.select(args)[0], versions)["pending"]
    changed = score.plan(args, score.select(args)[0], dict(versions, ea="e2"))
    assert changed["pending"] == ["ea"]
    assert score.collect(args, changed, {})["joint"] is None
    (folder / "edited.mp4").write_bytes(b"new video")
    assert score.plan(args, score.select(args)[0], versions)["pending"] == ["pc", "ea"]
    (folder / "edited.mp4").unlink()
    assert "Missing or empty candidate" in score.plan(args, score.select(args)[0], versions)["error"]


def test_joint_denominator_and_cf_are_independent():
    def row(ea, pc, joint, cf):
        return dict(ea=ea, pc=pc, joint=joint, cf=cf, cf_proxy=None, error="" if ea else "missing")
    summary = score.summarize([row(4, 4, 1, 0.5), row(3, 5, 0, -0.5), row(None, 5, None, None)])
    assert summary["ea"] == 3.5 and summary["pc_n"] == 3
    assert summary["joint_pct"] == 50 and summary["joint_n"] == 2
    assert summary["cf"] == 0 and summary["cf_n"] == 2 and summary["cf_proxy"] is None
    assert summary["failed"] == 1


def test_upstream_cf_validity_and_prediction_identity(tmp_path):
    args = make_args(tmp_path, "--cf", "existing")
    row = dict(split="simulation", id="simulation/ball/edit", sha256={"candidate": "a"})
    worker.save(args.cf_work / "inputs.json", {row["id"]: row["sha256"]})
    item = dict(name="sim__ball__edit", valid=True, s={"minimax_h3": {"kq": -0.25, "nkey": 3}})
    cf = args.cf_work / "cf_sim_final.json"
    worker.save(cf, [item])
    tracked = score.track_scores(args, [row])
    assert tracked[row["id"]]["cf"] == -0.25
    worker.save(cf, [dict(item, valid=False)])
    assert score.track_scores(args, [row])[row["id"]]["cf"] is None
    with pytest.raises(ValueError, match="Changed tracking input"):
        score.track_scores(args, [dict(row, sha256={"candidate": "b"})])


@pytest.mark.parametrize("invalid", [True, 0, 6, 3.5, "4"])
def test_malformed_judge_results_are_not_scores(invalid):
    with pytest.raises(ValueError):
        judge._answer(json.dumps(dict(score=invalid, evidence="x", limitation="")))
