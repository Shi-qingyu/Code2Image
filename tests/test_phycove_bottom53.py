"""Exercise the full batch driver without a GPU, real videos or API requests."""

import json
from types import SimpleNamespace

from code2image.bench import phycove_bottom53 as batch
from code2image.video_edit.cache import Stage, read


def test_partial_run_cache_and_rescore(tmp_path, monkeypatch):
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
        split = cmd[cmd.index("--split") + 1]
        calls.append(split)
        assert [s[7:] for s in cmd if s.startswith("--case=")] == groups[split]
        assert env["CUDA_VISIBLE_DEVICES"] == "2,3"
        root = out / "predicted" / split
        for i, name in enumerate(groups[split]):
            stage = Stage(root, root / "cases" / name, "refine", {}, {}, ["output.mp4"])
            if len(calls) == 3 and i == 0:
                # A failed rerun leaves an old video and receipt on disk.
                continue
            if stage.hit():
                stage.log("cached")
            else:
                with stage.publish() as work:
                    (work / "output.mp4").write_bytes(b"new")
        return SimpleNamespace(returncode=int(len(calls) == 3))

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
    flags = ["--out", str(out), "--data", str(data), "--devices", "2,3"]
    assert batch.run(flags) == 0
    summary = out / "scores/paired_summary.json"
    assert read(summary)["joint_pct"] == dict(n=53, h3=0, ours=100, delta=100)
    assert batch.run(flags) == 1
    assert read(summary)["paired"] == 52
    assert read(out / "scores/summary.json")["overall"]["failed"] == 1
    assert batch.run([*flags, "--score-only"]) == 1
    assert calls == ["simulation", "real"] * 2
    assert judged == [53, 0, 0]
