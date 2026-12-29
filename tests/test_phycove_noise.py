"""Run the sweep end to end with a fake H3 worker and Qwen judge."""

from contextlib import contextmanager
from pathlib import Path

import pytest

from code2image.bench import phycove_noise as sweep
from code2image.video_edit.cache import Stage, digest, read
from code2image.runtime import write_json


NAME = "phone/weight"
ID = f"simulation/{NAME}"


def make_control(root):
    source, draft, target = (root / name for name in ("source.mp4", "draft.mp4", "target.mp4"))
    for path in (source, draft, target):
        path.write_bytes(path.name.encode())
    args = sweep.options(["--input", str(root), "--model", "model"])
    item = dict(case=NAME, source=str(source), draft=str(draft), source_sha256=digest(source),
                draft_sha256=digest(draft), instruction="Double the phone mass.")
    cfg = dict(model=args.model, steps=200, seed=42, strength=0.5, noise_mode="global",
               pipeline=sweep.refine.PIPELINE, sglang=sweep.refine.SGLANG_VERSION, code="previous")
    stage = Stage(root, root / "predicted/simulation/cases" / NAME, "refine", item, cfg, sweep.FILES)
    spec = dict(id=stage.key, draft_sha256=digest(draft), path=str(draft), strength=0.5)
    with stage.publish() as work:
        body = sweep.h3.payload(**sweep.refine._draft_parameters(args, item, spec))
        write_json(work / "output.request.json", body)
        write_json(work / "draft_init.json", dict(spec, pipeline=cfg["pipeline"], sglang=cfg["sglang"],
                                                  seed=42, full_steps=200, denoise_steps=15, video_sigma=0.493))
        (work / "output.mp4").write_bytes(b"control")
    config = dict(judge="qwen", model=str(root / "qwen"), algorithms=dict(ea="a", pc="p"))
    case = dict(id=ID, name=NAME, split="simulation", source=str(source), target=str(target),
                category="rigid", edit_type="Modify", onset=0, instruction=item["instruction"],
                sha256=dict(candidate=digest(stage.folder / "output.mp4"), source=digest(source),
                            target=digest(target)), keys=dict(ea="base_ea", pc="base_pc"))
    sweep.save(root / "scores/manifest.json", dict(config=config, cases=[case]))
    for axis, key in case["keys"].items():
        sweep.save(root / "scores/cases" / ID / f"{axis}.json",
                   dict(signature=key, id=ID, axis=axis, result=dict(score=2)))
    return body


def test_matched_sweep_and_resume(tmp_path, monkeypatch):
    batch = tmp_path / "control"
    batch.mkdir()
    body = make_control(batch)
    h3_root, out = tmp_path / "h3", tmp_path / "sweep"
    baseline = h3_root / ID / "edited.mp4"
    baseline.parent.mkdir(parents=True)
    baseline.touch()
    flags = ["--input", str(batch), "--model", "model", "--out", str(out),
             "--case", NAME, "--h3-baseline-root", str(h3_root), "--devices", "0,1"]
    sessions, requests, scored, grids = [], [], [], []

    @contextmanager
    def service(*args, env_overrides):
        session = Path(env_overrides["CODE2IMAGE_H3_SESSION"])
        sessions.append(read(session / "jobs.json"))
        yield session

    def generate(session, *, output, timeout, **params):
        spec = params["draft_init"]
        assert sessions[-1][spec["id"]] == spec
        expected = dict(body, diffusers_kwargs={"code2video_draft_init": spec})
        assert sweep.h3.payload(**params) == expected
        assert spec["path"] == str(batch / "draft.mp4") and spec["draft_sha256"] == digest(batch / "draft.mp4")
        requests.append(spec["strength"])
        output.write_bytes(str(spec["strength"]).encode())
        write_json(session / (spec["id"] + ".json"),
                   dict(spec, pipeline=sweep.refine.PIPELINE, sglang=sweep.refine.SGLANG_VERSION,
                        seed=42, full_steps=200, start_index=167, denoise_steps=33, video_sigma=spec["strength"]))

    def dispatch(args, pending):
        for task in pending:
            scored.append(task["id"])
            assert Path(task["candidate"]).name == "output.mp4"
            for axis in task["pending"]:
                sweep.save(args.out / "cases" / task["id"] / f"{axis}.json",
                           dict(id=task["id"], axis=axis, attempt=task["attempt"],
                                signature=task["keys"][axis], result=dict(score=4)))

    monkeypatch.setattr(sweep.inference, "local_service", service)
    monkeypatch.setattr(sweep.h3, "generate", generate)
    monkeypatch.setattr(sweep.phycove_media, "check_clip", lambda *a, **kw: None)
    monkeypatch.setattr(sweep.phycove_media, "remove_audio", lambda *a: None)
    monkeypatch.setattr(sweep.metrics, "measure", lambda *a: dict(source_mae=10., draft_motion=0.6))
    monkeypatch.setattr(sweep.phycove_media, "compare",
                        lambda panels, dest, columns: grids.append(([name for name, _ in panels], columns)))
    monkeypatch.setattr(sweep.score, "versions", lambda _: dict(ea="a", pc="p"))
    monkeypatch.setattr(sweep.score, "dispatch", dispatch)
    assert sweep.run([*flags, "--dry-run"]) == 0 and not out.exists()
    assert sweep.run([*flags, "--report-only"]) == 0
    summary = read(out / "summary.json")
    assert summary["paired_cases"] == 0 and summary["available"]["0.50"]["ea"] == 2
    assert not sessions and not scored and not grids
    assert sweep.run(flags) == 0
    assert len(sessions) == 1 and requests == [0.7, 0.8, 0.9, 0.95]
    assert len(set(scored)) == 4
    assert grids == [(["Source", "Target", "H3 baseline", "Draft", "strength 0.50", "strength 0.70",
                       "strength 0.80", "strength 0.90", "strength 0.95"], 3)]
    summary = read(out / "summary.json")
    assert summary["paired_cases"] == 1 and summary["paired"]["0.95"]["pc"] == 4
    assert sweep.run(flags) == 0
    assert len(sessions) == 1 and len(scored) == 4
    (out / "s0.80" / ID / "output.mp4").write_bytes(b"interrupted")
    assert sweep.run(flags) == 0
    assert len(sessions) == 2 and requests[4:] == [0.8]
    (batch / "draft.mp4").write_bytes(b"new draft")
    with pytest.raises(ValueError, match="changed"):
        sweep.run(flags)
    assert (batch / "predicted/simulation/cases" / NAME / "output.mp4").read_bytes() == b"control"


def test_paired_metrics_use_same_cases_for_all_strengths(tmp_path):
    rows = [dict(id=name, strength=strength, status="ready", draft_motion=0.7, ea=4)
            for strength in sweep.STRENGTHS for name in ("first", "second")]
    rows[0]["draft_motion"] = None
    rows[1]["ea"] = None
    sweep.report(sweep.options(["--out", str(tmp_path)]), rows)
    summary = read(tmp_path / "summary.json")
    assert summary["available"]["0.70"]["draft_motion_n"] == 2
    for group in summary["paired"].values():
        assert group["ready"] == 2 and group["draft_motion_n"] == group["ea_n"] == 1
