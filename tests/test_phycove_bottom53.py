"""Exercise the full batch driver without a GPU, real videos or API requests."""

import json
from types import SimpleNamespace

import pytest

from code2image.bench import phycove_bottom53 as batch
from code2image.video_edit.cache import Stage, read


@pytest.mark.parametrize("workflow", ["direct", "focused"])
def test_partial_run_cache_and_rescore(tmp_path, monkeypatch, workflow):
    baseline, groups = batch.selection()
    assert len(baseline) == 53 and sum(v["pc"] == 1 for v in baseline.values()) == 50
    out, data = tmp_path / "experiment", tmp_path / "data"
    for split, names in groups.items():
        directory = data if split == "simulation" else data / "real"
        directory.mkdir()
        (directory / "src.mp4").write_bytes(b"source")
        (directory / "gt.mp4").write_bytes(b"target")
        sources, edits, metadata = {}, [], []
        for name in names:
            scene, case = name.split("/")
            sources[scene] = dict(scene=scene, video="src.mp4")
            edits.append(dict(scene=scene, case_id=case, prompts={"quantitative": {"en": "Edit."}}))
            metadata.append(json.dumps(dict(id=name, scene=scene, case_id=case, frames=96,
                fps=24, applies_from_frame=1, application_time_sec=0, edit_dsl="DELETE ball",
                interaction_category="rigid_rigid", prompt_quantitative_en="Edit.",
                source_file_name="src.mp4", file_name="gt.mp4")))
        (directory / "metadata.jsonl").write_text("\n".join(metadata))
        (directory / "benchmark_manifest.json").write_text(json.dumps(
            dict(sources=list(sources.values()), edits=edits)))

    calls, judged = [], []
    def generate(cmd, cwd, env):
        selected = cmd[cmd.index("--split") + 1]
        calls.append(selected)
        cfg = batch.edit.options(["run", *cmd[2:]])
        assert cfg.workflow == workflow
        if workflow == "focused" and cfg.noise_mode == "global":
            assert (cfg.noise_schedule, cfg.noise_strength, cfg.steps) == ("exact", 0.8, 200)
            if cfg.stop_after == "render" and not cfg.dry_run:
                assert (cfg.worker_mode, cfg.scene_workers) == ("resident", 2)
        requested = [s[7:] for s in cmd if s.startswith("--case=")]
        if selected == "both":
            assert requested == [f"{split}/{name}" for split, names in groups.items() for name in names]
        else:
            assert requested == groups[selected]
        assert env["CUDA_VISIBLE_DEVICES"] == "2,3"
        if cfg.dry_run:
            return SimpleNamespace(returncode=0)
        rerun = calls.count(selected) == 2 and selected in ("simulation", "both")
        for i, item in enumerate(requested):
            split, name = item.split("/", 1) if selected == "both" else (selected, item)
            root = out / "predicted" / split
            if workflow == "focused":
                draft = root / "drafts" / (name + ".mp4")
                draft.parent.mkdir(parents=True, exist_ok=True)
                draft.write_bytes(b"draft")
                Stage(root, root / "cases" / name, "render", {}, {}, []).log("cached")
                if cfg.stop_after == "render":
                    continue
            stage = Stage(root, root / "cases" / name, "refine", {}, {}, ["output.mp4"])
            if rerun and i == 0:
                # A failed rerun leaves an old video and receipt on disk.
                continue
            if stage.hit():
                stage.log("cached")
            else:
                with stage.publish() as work:
                    (work / "output.mp4").write_bytes(b"new")
        return SimpleNamespace(returncode=int(rerun))

    def dispatch(args, pending):
        judged.append(len(pending))
        for row in pending:
            assert row["candidate"].endswith("/output.mp4")
            for axis in row["pending"]:
                result = dict(cf_proxy=0.5) if axis == "cf_proxy" else dict(score=4)
                batch.score.worker.save(args.out / "cases" / row["id"] / f"{axis}.json",
                    dict(id=row["id"], axis=axis, attempt=row["attempt"],
                         signature=row["keys"][axis], result=result))

    monkeypatch.setattr(batch.gpt_tasks, "make_client", lambda cfg: None)
    monkeypatch.setattr(batch.subprocess, "run", generate)
    monkeypatch.setattr(batch.score, "versions", lambda _: dict(ea="e", pc="p", cf_proxy="c"))
    monkeypatch.setattr(batch.score, "dispatch", dispatch)
    flags = ["--out", str(out), "--data", str(data), "--devices", "2,3", "--workflow", workflow]
    assert batch.run(flags) == 0
    summary = out / "scores/paired_summary.json"
    assert read(summary)["joint_pct"] == dict(n=53, h3=0, ours=100, delta=100)
    assert batch.run(flags) == 1
    assert read(summary)["paired"] == 52
    assert read(out / "scores/summary.json")["overall"]["failed"] == 1
    assert batch.run([*flags, "--score-only"]) == 1
    assert calls == (["both"] if workflow == "focused" else ["simulation", "real"]) * 2
    assert judged == [53, 0, 0]
    if workflow == "focused":
        report = read(out / "generation_summary.json")
        assert (report["render"], report["refine"], report["incomplete"]) == (53, 52, 1)
        assert report["failed"] == 0
        assert batch.run([*flags, "--stop-after", "render",
                          "--worker-mode", "resident", "--scene-workers", "2"]) == 0
        assert calls[-1] == "both"
        assert read(out / "generation_summary.json")["goal"] == "render"
        assert judged == [53, 0, 0]
        for pair in (["--worker-mode", "isolated"], ["--noise-mode", "none"]):
            calls.clear()
            assert batch.run([*flags, "--dry-run", *pair]) == 0
            assert calls == ["simulation", "real"]


def test_focused_report_shared_failure_and_unstarted_jobs(tmp_path):
    root = tmp_path / "simulation"
    names = ["one/edit_a", "one/edit_b", "two/edit_c"]
    Stage(root, root / "cases" / names[0], "refine", {}, {}, []).log("complete")
    offset = (root / "manifest.jsonl").stat().st_size
    Stage(root, root / "sources/one", "assets", {}, {}, []).log("failed", "no visible mask")
    rows = batch.focused_rows(root, names, batch.stage_events(root, offset), "refine")
    assert [r["status"] for r in rows] == ["failed", "failed", "incomplete"]
    assert rows[0]["failed_stage"] == "assets" and rows[1]["reason"] == "no visible mask"
    assert not rows[0]["refine"]
