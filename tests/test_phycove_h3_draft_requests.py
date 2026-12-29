"""Exercise the driver without importing the SGLang worker or starting a GPU job."""

from contextlib import contextmanager
from pathlib import Path

import pytest

from code2image.bench import h3
from code2image.runtime import write_json
from code2image.video_edit import refine
from code2image.video_edit.__main__ import options
from code2image.video_edit.cache import read
from code2image.video_edit.dataset import Case
from code2image.video_edit.h3_draft import PIPELINE, SGLANG_VERSION


def arguments(tmp_path, *extra):
    return options(["run", "--start-at", "refine", "--devices", "0,1",
                    "--data", str(tmp_path), "--out", str(tmp_path / "out"),
                    "--draft-root", str(tmp_path / "drafts"), *extra])


def test_draft_cli_and_legacy_service(tmp_path):
    args = arguments(tmp_path)
    assert (args.noise_mode, args.steps, args.noise_strength) == ("global", 200, 0.5)
    external = ["--ref2va-url", "http://localhost:30010"]
    with pytest.raises(SystemExit):
        arguments(tmp_path, *external)
    legacy = arguments(tmp_path, "--noise-mode", "none", *external)
    assert legacy.steps == 50 and legacy.noise_strength is None
    with pytest.raises(SystemExit):
        arguments(tmp_path, "--noise-strength", "1")


@pytest.mark.parametrize("split,acknowledge", [("simulation", False), ("simulation", True), ("real", True)])
def test_single_reference_and_worker_receipt(tmp_path, monkeypatch, split, acknowledge):
    args = arguments(tmp_path, "--split", split, "--h3-baseline-root", str(tmp_path / "h3"))
    case = Case("ball", "fast", tmp_path / "source.mp4", "Increase initial speed by 20%.")
    case.source.write_bytes(b"source")
    draft = args.draft_root / "ball/fast.mp4"
    draft.parent.mkdir(parents=True)
    draft.write_bytes(b"draft")
    data = tmp_path / "real" if split == "real" else tmp_path
    data.mkdir(exist_ok=True)
    target = data / "target.mp4"
    baseline = args.h3_baseline_root / split / case.name / "edited.mp4"
    write_json(data / "benchmark_manifest.json", dict(edits=[
        dict(scene=case.scene, case_id=case.case_id, edited_video=target.name)]))
    folder = args.out / args.mode / args.split / "cases" / case.name
    calls, comparisons = [], []

    @contextmanager
    def service(args, name, command, devices, port, *, env_overrides):
        assert command[-2:] == ["--pipeline-class-name", PIPELINE]
        assert env_overrides["SGLANG_EXTERNAL_MODEL_PACKAGE"].endswith(".h3_draft_pipeline")
        yield Path(env_overrides["CODE2IMAGE_H3_SESSION"])

    def generate(session, *, output, timeout, **params):
        calls.append(params)
        body = h3.payload(**params)
        assert body["conditions"] == [
            dict(role="reference", type="video", uri=case.source.as_uri())]
        assert case.instruction in body["prompt"] and "<Video 2>" not in body["prompt"]
        assert h3.REFERENCE_PREFIX not in body["prompt"]
        assert str(target) not in str(body) and str(baseline) not in str(body)
        spec = body["diffusers_kwargs"]["code2video_draft_init"]
        assert spec["path"] == str(draft)
        assert read(session / "jobs.json")[spec["id"]] == spec
        output.write_bytes(b"video")
        if acknowledge:
            write_json(session / (spec["id"] + ".json"),
                       dict(spec, pipeline=PIPELINE, sglang=SGLANG_VERSION, seed=args.seed,
                            full_steps=args.steps, start_index=185, denoise_steps=15, video_sigma=0.493))

    monkeypatch.setattr(refine.inference, "local_service", service)
    monkeypatch.setattr(h3, "generate", generate)
    monkeypatch.setattr(refine.phycove_render, "enhance", lambda *a: pytest.fail("unexpected PE"))
    monkeypatch.setattr(refine.phycove_media, "check_clip", lambda *a, **kw: None)
    monkeypatch.setattr(refine.phycove_media, "remove_audio", lambda path: None)
    monkeypatch.setattr(refine.phycove_media, "compare", lambda *a: comparisons.append(a))
    if not acknowledge:
        with pytest.raises(RuntimeError, match="did not acknowledge"):
            refine.run(args, [case])
        assert not (folder / "output.mp4").exists()
        return
    refine.run(args, [case])
    assert read(folder / "draft_init.json")["denoise_steps"] == 15
    assert (folder / "output.mp4").read_bytes() == b"video"
    expected = [("Source", case.source), ("Target", target), ("Output", folder / "output.mp4")]
    assert comparisons == [(expected, folder / "comparison.mp4")]
    # A newly available baseline should only change the comparison on a cache hit.
    baseline.parent.mkdir(parents=True)
    baseline.write_bytes(b"baseline")
    refine.run(args, [case])
    assert len(calls) == 1
    assert comparisons[-1] == ([*expected[:2], ("H3 baseline", baseline), expected[2]],
                                folder / "comparison.mp4")
    args.noise_strength = 0.49
    refine.run(args, [case])
    assert len(calls) == 2


def test_request_only_is_identical_to_live_h3_and_does_not_publish_a_refinement(tmp_path, monkeypatch):
    args = arguments(tmp_path, "--workflow", "focused", "--request-only", "--devices", "")
    assert args.request_only and args.noise_schedule == "exact" and args.noise_strength == 0.8
    case = Case("tank", "dry", tmp_path / "source.mp4", "Remove the water.")
    case.source.write_bytes(b"source")
    draft = args.draft_root / (case.name + ".mp4")
    draft.parent.mkdir(parents=True)
    draft.write_bytes(b"dry tank")
    write_json(tmp_path / "benchmark_manifest.json", dict(edits=[
        dict(scene=case.scene, case_id=case.case_id, edited_video="not_loaded.mp4")]))
    root = args.out / args.mode / args.split
    folder = root / "cases" / case.name
    request = root / "requests" / case.name / "output.request.json"
    checked = []
    monkeypatch.setattr(refine.phycove_media, "check_clip", lambda path, **kw: checked.append(path))
    monkeypatch.setattr(refine.inference, "local_service", lambda *a, **kw: pytest.fail("unexpected GPU"))
    monkeypatch.setattr(refine.phycove_render, "enhance", lambda *a: pytest.fail("unexpected PE"))
    refine.run(args, [case])
    body = read(request)
    spec = body["diffusers_kwargs"]["code2video_draft_init"]
    assert spec["schedule"] == "exact" and spec["strength"] == 0.8
    assert body["num_inference_steps"] == 200 and body["flow_shift"] == 12.0
    assert "not_loaded" not in str(body)
    assert checked == [case.source, draft]
    assert not folder.exists()
    refine.run(args, [case])
    assert checked == [case.source, draft]

    @contextmanager
    def service(*args, env_overrides):
        session = Path(env_overrides["CODE2IMAGE_H3_SESSION"])
        assert read(session / "jobs.json") == {spec["id"]: spec}
        yield session

    def generate(session, *, output, timeout, **params):
        assert h3.payload(**params) == body
        output.write_bytes(b"video")
        write_json(session / (spec["id"] + ".json"),
                   dict(spec, pipeline=PIPELINE, sglang=SGLANG_VERSION, seed=args.seed,
                        full_steps=args.steps, start_index=150, denoise_steps=50, video_sigma=0.79))

    args = arguments(tmp_path, "--workflow", "focused")
    monkeypatch.setattr(refine.inference, "local_service", service)
    monkeypatch.setattr(h3, "generate", generate)
    with pytest.raises(RuntimeError, match="receipt does not match"):
        refine.run(args, [case])
    assert not (folder / "output.mp4").exists()
    assert read(request) == body
