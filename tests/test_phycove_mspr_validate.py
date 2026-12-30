"""Strict batch protocol tests. No weights, network, real videos or target files."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from code2image.mspr import validate
from code2image.runtime import write_json
from code2image.video_edit.cache import read, signature


def _inputs(root):
    data = root / "data"
    data.mkdir()
    (data / "only-source.mp4").write_bytes(b"source")
    edits = [dict(scene="sample", case_id=f"edit_{i}", target_video="does-not-exist.mp4",
                  prompts={"quantitative": {"en": f"Instruction {i}"}}) for i in range(3)]
    write_json(data / "benchmark_manifest.json",
               dict(sources=[dict(scene="sample", video="only-source.mp4")], edits=edits))
    return ["--data", str(data), "--devices", "2,5", "--gpt-model", "test-model",
            "--out", str(root / "out"),
            *[f"--case=simulation/sample/edit_{i}" for i in range(3)]]


def _outputs(folder, instruction, fallback=False):
    source = folder / "source"
    (source / "attempts/ground").mkdir(parents=True)
    obj = dict(id="x", roles=["target"], motion="still", appearance="round", keyframe=0,
               bbox_2d=[20, 30, 40, 50], observations=[dict(frame_index=5, bbox_2d=[20, 30, 40, 50], note="ok")])
    output = json.dumps(dict(objects=[obj], new_object=False, ambiguity=""))
    _, grounding, changes = validate.perception.parse_grounding(output, [0, 5])
    root = folder / "model_io"
    slot = root / "01_qwen/calls/0000"
    (slot / "input").mkdir(parents=True)
    (slot / "output").mkdir()
    (slot / "input/system.txt").write_text("system")
    (slot / "input/prompt.json").write_text("{}")
    (slot / "output/response.txt").write_text(output)
    for i in (0, 5):
        (slot / f"input/frame_{i:05d}.png").touch()
    write_json(source / "attempts/ground/000.json",
               dict(selected=True, indices=[0, 5], output=output, normalization=changes,
                    input_sha256=hashlib.sha256(b"system{}").hexdigest()))
    for stage, name in (("02_sam3", "candidates.json"), ("03_sam3d", "prediction.json")):
        slot = root / stage / "calls/0000"
        (slot / "input").mkdir(parents=True)
        (slot / "output").mkdir()
        (slot / "input/image.png").touch()
        write_json(slot / "input/request.json", {})
        write_json(slot / "output" / name, {})
    write_json(source / "grounding.json", dict(grounding, instruction=instruction))
    write_json(source / "scene_assets.json", {"objects": []})
    write_json(source / "tracks.json", {})
    (folder / "source.jpg").write_bytes(b"montage")
    (folder / "draft.mp4").write_bytes(b"draft")
    model = {"objects": [{"object_id": "x", "physical_proxy": {"type": "fixed"}, "binding": "rigid"}]}
    write_json(folder / "model.json", model)
    n = 4 if fallback else 1
    calls = [dict(kind="tools", round=0)] + [dict(kind="candidate", round=i) for i in range(n)]
    for i, call in enumerate(calls):
        slot = root / f"04_gpt/calls/{i:04d}"
        (slot / "input").mkdir(parents=True)
        (slot / "output").mkdir()
        write_json(slot / "input/prompt.json", {"i": i})
        (slot / "output/response.txt").write_text("reply")
        call.update(request=signature({"i": i}), response=signature("reply"))
    trials = [dict(round=i, executable=not fallback, issues=["bad"] if fallback else [],
                   proposal={} if fallback else model) for i in range(n)]
    selected = None if fallback else 0
    trace = dict(instruction=instruction, planner="Planner", max_corrections=3, corrections=n-1,
                 attempts=trials, gpt_calls=calls, selected_round=selected, fallback=fallback)
    write_json(folder / "trace.json", trace)
    write_json(folder / "simulation.json",
               dict(status="fallback" if fallback else "checks_passed", selected_round=selected,
                    corrections=n-1, frames=96, fps=24, metrics={"x": {}},
                    bindings={"x": {"gaussians": 10}}, render={"frames_with_assets": 96},
                    issues=[{"category": "instruction"}] if fallback else []))


def test_batch_isolated_live_inputs_and_complete_denominator(tmp_path, monkeypatch):
    args = _inputs(tmp_path)
    out = tmp_path / "out"
    calls = []

    def worker(cmd, *, cwd, env, stdout, stderr):
        calls.append(cmd)
        assert env["CUDA_VISIBLE_DEVICES"] == "2,5"
        assert "--qwen-devices=2,5" in cmd and "--sam3d-device=2" in cmd
        assert "--render" in cmd and "--source-colors" in cmd and "--save-model-io" in cmd
        assert "--max-corrections=3" in cmd
        assert all("--proposal" not in item and "--source-dir" not in item
                   and "does-not-exist" not in item for item in cmd)
        flags = dict(arg.split("=", 1) for arg in cmd if "=" in arg)
        assert Path(flags["--source-video"]).read_bytes() == b"source"
        instruction = flags["--instruction"]
        if instruction == "Instruction 1":
            stdout.write("[mspr] sam3d\nworker failed\n")
            return SimpleNamespace(returncode=1)
        _outputs(Path(flags["--out"]), instruction, fallback=instruction == "Instruction 2")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(validate.gpt_tasks, "make_client", lambda args: None)
    monkeypatch.setattr(validate.subprocess, "run", worker)
    monkeypatch.setattr(validate, "compare", lambda panels, output: output.write_bytes(b"comparison"))
    monkeypatch.setattr(validate, "check_clip", lambda path: dict(frames=96, fps=24))
    assert validate.run(args) == 1
    summary = read(out / "summary.json")
    assert summary["selected"] == 3 and summary["rendered"] == 2
    assert summary["checks_passed"] == summary["failed"] == summary["fallback"] == 1
    assert summary["normalized_groundings"] == 2 and summary["with_removals"] == 0
    assert summary["failed_stages"] == {"sam3d": 1}
    assert summary["semantic_correctness"] == "not_certified"
    assert "edit_1/model_io/index.html" in (out / "index.html").read_text()
    assert read(out / "cases/simulation/sample/edit_1/model_io/info.json")["failed_stage"] == "sam3d"
    assert (out / "cases/simulation/sample/edit_0/model_io/05_simulation/output/comparison.mp4").is_file()
    assert validate.run([*args, "--resume"]) == 1
    assert len(calls) == 3  # a fallback or failure never earns another set of attempts
    with pytest.raises(ValueError, match="Resume"):
        validate.run([*args, "--resume", "--max-corrections", "1"])
    (out / "cases/simulation/sample/edit_0/model.json").write_text("{}")
    with pytest.raises(ValueError, match="changed"):
        validate.run([*args, "--resume"])


def test_no_inference_or_files_on_dry_run(tmp_path, monkeypatch, capsys):
    args = _inputs(tmp_path)
    monkeypatch.setattr(validate.gpt_tasks, "make_client", lambda _: pytest.fail("model call"))
    monkeypatch.setattr(validate.subprocess, "run", lambda *a, **kw: pytest.fail("worker"))
    assert validate.run([*args, "--dry-run"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert len(plan["inputs"]) == 3
    assert all(set(row) == {"id", "video_sha256", "instruction"} for row in plan["inputs"])
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("override", [
    ["--proposal", "model.json"], ["--source-dir", "old_run"],
    ["--max-corrections", "4"], ["--devices", "1,1"], ["--instruction", "edit"],
])
def test_prohibited_overrides(override):
    with pytest.raises(SystemExit):
        validate.options(override)


def test_interrupted_case_is_not_retried(tmp_path):
    key = "simulation/sample/test"
    (tmp_path / "records" / key).mkdir(parents=True)
    assert validate.resume_row(tmp_path, key)["status"] == "interrupted"


def test_source_change_after_selection_is_rejected(tmp_path):
    args = validate.options(_inputs(tmp_path))
    cases = validate.select(args)
    cfg = validate.protocol(args, cases)
    key = next(iter(cases))
    cases[key].source.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Input differs"):
        validate.check_inputs(cfg, key, cases[key])


def test_failed_grounding_surfaces_the_parser_error(tmp_path, monkeypatch):
    args = validate.options(_inputs(tmp_path))
    cases = validate.select(args)
    key = next(iter(cases))
    out = tmp_path / "out"

    def worker(cmd, *, stdout, **kwargs):
        path = out / "cases" / key / "source/attempts/ground"
        path.mkdir(parents=True)
        write_json(path / "000.json", {"selected": False, "error": "invalid box at unseen frame"})
        stdout.write("[mspr] qwen\n")
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(validate.subprocess, "run", worker)
    row = validate.execute(out, key, cases[key], validate.protocol(args, cases), "2,5", None)
    assert row["failed_stage"] == "qwen" and "invalid box at unseen frame" in row["error"]


def test_audit_detects_edited_grounding_and_missing_normalization(tmp_path):
    _outputs(tmp_path, "Edit")
    path = tmp_path / "source/grounding.json"
    original = read(path)
    write_json(path, dict(original, ambiguity="manually changed"))
    with pytest.raises(ValueError, match="recorded Qwen"):
        validate.audit(tmp_path, "Edit", 3)
    write_json(path, original)
    receipt = tmp_path / "source/attempts/ground/000.json"
    write_json(receipt, dict(read(receipt), normalization=[]))
    with pytest.raises(ValueError, match="recorded Qwen"):
        validate.audit(tmp_path, "Edit", 3)


def test_model_archive_must_agree_with_actual_gpt_reply(tmp_path):
    _outputs(tmp_path, "Edit")
    validate.archive.verify_calls(tmp_path)
    path = tmp_path / "model_io/04_gpt/calls/0001/output/response.txt"
    path.write_text("unexpected")
    with pytest.raises(ValueError, match="GPT text"):
        validate.archive.verify_calls(tmp_path)


def test_zero_splat_frames_only_allowed_for_matching_removals(tmp_path, monkeypatch):
    instruction = "From frame 5 onwards, remove the object."
    _outputs(tmp_path, instruction)
    monkeypatch.setattr(validate, "check_clip", lambda path: dict(frames=96, fps=24))
    path = tmp_path / "simulation.json"
    sim = read(path)
    sim["render"]["frames_with_assets"] = 0
    write_json(path, sim)
    with pytest.raises(ValueError, match="render report"):
        validate.audit(tmp_path, instruction, 3)
    model = read(tmp_path / "model.json")
    model["objects"][0]["intervention"] = [dict(type="remove", frame_index=4)]
    trace = read(tmp_path / "trace.json")
    trace["attempts"][0]["proposal"] = model
    write_json(tmp_path / "model.json", model)
    write_json(tmp_path / "trace.json", trace)
    sim["bindings"]["x"] = dict(gaussians=0, remove_frame=4, source_before_removal=True)
    sim["render"]["removed_from_frame"] = {"x": 4}
    write_json(path, sim)
    row = validate.audit(tmp_path, instruction, 3)
    assert row["removal_count"] == 1 and row["gaussians"] == 0 and row["grounding_normalizations"] == 1
    sim["render"]["removed_from_frame"] = {"x": 5}
    write_json(path, sim)
    with pytest.raises(ValueError, match="render report"):
        validate.audit(tmp_path, instruction, 3)


def test_fallback_after_provider_failures_is_visible(tmp_path, monkeypatch):
    _outputs(tmp_path, "Edit", fallback=True)
    trace = read(tmp_path / "trace.json")
    trace["gpt_calls"] = [dict(round=i, kind="request_error") for i in range(4)]
    write_json(tmp_path / "trace.json", trace)
    monkeypatch.setattr(validate, "check_clip", lambda path: dict(frames=96, fps=24))
    row = validate.audit(tmp_path, "Edit", 3)
    assert row["status"] == "fallback" and row["no_candidate_response"]
    assert row["request_errors"] == row["gpt_calls"] == 4


def test_replay_budget_and_candidate_mismatch_are_rejected(tmp_path):
    _outputs(tmp_path, "Edit")
    trace = read(tmp_path / "trace.json")
    for change in [dict(planner="Replay"), dict(corrections=4),
                   dict(gpt_calls=trace["gpt_calls"] * 3)]:
        write_json(tmp_path / "trace.json", dict(trace, **change))
        with pytest.raises(ValueError, match="provenance"):
            validate.audit(tmp_path, "Edit", 3)
    write_json(tmp_path / "trace.json", trace)
    write_json(tmp_path / "model.json", {"objects": []})
    with pytest.raises(ValueError, match="differs"):
        validate.audit(tmp_path, "Edit", 3)
