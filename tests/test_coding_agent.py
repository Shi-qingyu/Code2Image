"""Routing, validation and credential boundaries of the opt-in coding agent."""

import io
import json

import pytest

from code2image import coding, full, gpt, planner, segmentation
from code2image.__main__ import main
from code2image.runtime import worker_environment


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    for var in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "PLANNER_URL", "PLANNER_MODEL"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(gpt.Client, "complete", lambda *a, **kw: pytest.fail("unexpected GPT call"))


def test_preflight_uses_gpt_without_local_planner(tmp_path, monkeypatch, capsys):
    options = ["full", "--coding-agent", "--check", "--out", str(tmp_path / "run"),
               "--masks-only", "--mask", f"basketball={full.ROOT / 'inputs/ball.jpg'}",
               "--devices", "", "--sglang", "missing"]
    with pytest.raises(SystemExit):
        main(options)
    assert "OPENAI_API_KEY" in capsys.readouterr().err
    monkeypatch.setenv("OPENAI_API_KEY", "test-secret")
    main(options)
    result = capsys.readouterr()
    assert "Planner: GPT" in result.out and "gpt-6.2-sol" in result.out
    assert "test-secret" not in result.out + result.err
    assert "OPENAI_API_KEY" not in worker_environment("python", "0")
    assert not (tmp_path / "run").exists()


def test_explicit_vlm_keeps_scene_planning_and_gpt_gets_metadata_only(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-secret")
    prompt = "碰撞后向右滚动"
    tasks = []

    def plan(req, timeout):
        tasks.append("vlm")
        assert req.full_url == "http://vlm/v1/chat/completions"
        assert "test-secret" not in str(req.header_items())
        reply = {"choices": [{"message": {"content": (full.ROOT / "examples/bounce.json").read_text()}}]}
        return io.BytesIO(json.dumps(reply).encode())

    def code(client, instructions, text, *, image=None):
        tasks.append("coding")
        assert image is None and str(full.ROOT) not in text
        assert "on_contact" in instructions and json.loads(text)["prompt"] == prompt
        return "import os", {"model": client.model, "effort": client.effort, "api": client.api}

    monkeypatch.setattr(planner, "urlopen", plan)
    monkeypatch.setattr(gpt.Client, "complete", code)
    with pytest.raises(SystemExit):
        main(["baseline", "--coding-agent", "--coding-repairs", "0", "--planner-url", "http://vlm/v1",
              "--image", str(full.ROOT / "inputs/ball.jpg"), "--prompt", prompt,
              "--draft-only", "--out", str(tmp_path), "--devices", ""])
    assert tasks == ["vlm", "coding"]
    assert (tmp_path / "planned.json").is_file()
    assert not (tmp_path / "prompt/program.py").exists()
    assert not (tmp_path / "prompt/hybrid.mp4").exists()


def test_gpt_can_repair_missing_box_before_segmentation(tmp_path, monkeypatch):
    image = full.ROOT / "inputs/ball.jpg"
    monkeypatch.setenv("OPENAI_API_KEY", "test-secret")
    inputs = []
    scene = json.loads((full.ROOT / "examples/sam3d_ball.json").read_text())

    def complete(client, instructions, text, *, image):
        inputs.append(text)
        assert "bbox_2d" in instructions and image.is_file()
        data = json.loads(json.dumps(scene))
        if len(inputs) == 1:
            data["objects"][0].pop("bbox_2d")
        return json.dumps(data), {"model": client.model, "effort": client.effort, "api": client.api}

    def prepare_masks(source, pending, out, **kwargs):
        assert source == image and pending == {"basketball": scene["objects"][0]["bbox_2d"]}
        out.mkdir()
        return {"basketball": out / "mask_000.png"}

    monkeypatch.setattr(gpt.Client, "complete", complete)
    monkeypatch.setattr(coding, "prepare_program", lambda *a: pytest.fail("unexpected coding"))
    monkeypatch.setattr(segmentation, "prepare_masks", prepare_masks)
    main(["full", "--coding-agent", "--image", str(image), "--prompt", "篮球下落",
          "--masks-only", "--out", str(tmp_path), "--devices", ""])
    assert len(inputs) == 2 and "missing bbox_2d" in inputs[1]
    assert len(json.loads((tmp_path / "planned.usage.json").read_text())["attempts"]) == 2
    assert json.loads((tmp_path / "inference.json").read_text())["status"] == "masks_ready"
