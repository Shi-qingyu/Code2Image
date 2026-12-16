"""Full-inference preflight, intermediate outputs and safe H3 retries."""

import json
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from code2image import baseline, full
from code2image.__main__ import main
from code2image.bench import h3
from code2image.runtime import worker_environment
from code2image.video import video_writer


@pytest.fixture
def image(tmp_path):
    path = tmp_path / "image.png"
    Image.new("RGB", (64, 32)).save(path)
    return path


def test_planner_ignores_empty_model_dirs_and_uses_selected_tp(tmp_path, monkeypatch):
    small = tmp_path / "Qwen3-VL-8B-Instruct"
    large = tmp_path / "Qwen3-VL-30B-A3B-Instruct"
    for folder in (small, large):
        folder.mkdir()
        (folder / "config.json").write_text("{}")
    (large / "model.safetensors").write_bytes(b"weights")
    monkeypatch.setattr(baseline, "LOCAL_PLANNER", small)
    args = SimpleNamespace(planner_model=None, planner_url=None, planner_tp=None, devices=["3", "4"])
    assert baseline.planner_settings(args) == (str(large), 2)
    args.devices = ["4"]
    assert baseline.planner_settings(args) == (str(large), 1)
    (small / "model.safetensors").write_bytes(b"weights")
    assert baseline.planner_settings(args) == (str(small), 1)
    index = {"weight_map": {"layer1": "model.safetensors", "layer2": "missing.safetensors"}}
    (small / "model.safetensors.index.json").write_text(json.dumps(index))
    assert baseline.planner_settings(args) == (str(large), 1)
    args.planner_tp = 2
    with pytest.raises(ValueError, match="planner-tp"):
        baseline.planner_settings(args)


def test_default_input_and_diagnostics(tmp_path, monkeypatch, capsys):
    for var in ("REF2VA_URL", "PLANNER_URL", "PLANNER_SGLANG_BIN"):
        monkeypatch.delenv(var, raising=False)
    out = tmp_path / "out"
    with pytest.raises(SystemExit):
        main(["full", "--check", "--out", str(out), "--devices", "1,2",
              "--sglang", str(tmp_path / "no-sglang"), "--sam3-python", "no-sam3-python",
              "--sam3d-repo", str(tmp_path / "no-sam3d")])
    logs = capsys.readouterr()
    assert "inputs/ball.jpg" in logs.out
    for stage in ("Planner", "SAM 3", "SAM 3D Objects", "H3"):
        assert stage in logs.err
    assert not out.exists()


def test_manual_segmentation_needs_no_models(tmp_path, image):
    out = tmp_path / "out"
    mask = tmp_path / "mask.png"
    Image.new("L", (64, 32), 1).save(mask)
    argv = ["full", "--out", str(out), "--image", str(image), "--devices", "",
            "--scene", str(full.ROOT / "examples/sam3d_ball.json"), "--masks-only",
            "--sam3-python", "absent", "--sam3d-python", "absent", "--sglang", "absent",
            "--mask", f"basketball={mask}"]
    main([*argv, "--check"])
    assert not out.exists()
    main(argv)
    assert json.loads((out / "inference.json").read_text())["status"] == "masks_ready"
    assert (out / "masks/mask_000.png").is_file() and not (out / "hybrid.mp4").exists()


def test_draft_resume_checks_response_before_replacing_previous_video(tmp_path, image, monkeypatch):
    draft = tmp_path / "hybrid.mp4"
    final = tmp_path / "final.mp4"
    final.write_bytes(b"previous")
    with video_writer(draft, 64, 32, 24) as write:
        for i in range(120):
            write(np.full((32, 64, 3), i, np.uint8))
    (tmp_path / "manifest.json").write_text(json.dumps({"seed": 11, "prompt": "弹起"}))
    argv = ["full", "--draft", str(draft), "--image", str(image), "--out", str(tmp_path),
            "--ref2va-url", "http://existing", "--devices", "", "--sglang", "absent",
            "--sam3d-repo", str(tmp_path / "no-model")]
    replies = iter([b"invalid video", draft.read_bytes()])

    def generate(url, *, output, **options):
        assert url == "http://existing"
        assert options["seed"] == 11 and options["caption"] == "弹起"
        assert options["reference"] == draft and options["image_reference"] == image
        output.write_bytes(next(replies))

    monkeypatch.setattr(h3, "generate", generate)
    main([*argv, "--check"])
    main([*argv, "--draft-only"])
    state = tmp_path / "inference.json"
    assert json.loads(state.read_text())["status"] == "draft_ready"
    assert (tmp_path / "final.request.json").is_file()
    with pytest.raises(SystemExit):
        main(argv)
    assert final.read_bytes() == b"previous"
    failed = json.loads(state.read_text())
    assert failed["stage"] == "ref2va" and failed["status"] == "failed"
    main(argv)
    assert final.read_bytes() == draft.read_bytes()
    assert json.loads(state.read_text())["final_info"]["frames"] == 120


def test_worker_environment_prefers_model_install(tmp_path, monkeypatch):
    executable = tmp_path / "bin/sglang"
    executable.parent.mkdir()
    executable.touch(mode=0o755)
    monkeypatch.setenv("LD_LIBRARY_PATH", "/host/torch/lib/:/driver/lib")
    env = worker_environment(executable, "2,5")
    assert env["LD_LIBRARY_PATH"] == "/driver/lib"
    assert env["CUDA_VISIBLE_DEVICES"] == "2,5"
    assert env["PATH"].split(":")[0] == str(executable.parent)
