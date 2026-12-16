"""Keep local Transformers, existing planner services and GPT routes independent."""

from contextlib import contextmanager
import json
from pathlib import Path
import sys

import pytest

from code2image import baseline, full, gpt, planner, vlm_worker
from code2image.__main__ import main


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    for name in ("PLANNER_MODEL", "PLANNER_URL", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(gpt.Client, "complete", lambda *a, **kw: pytest.fail("unexpected GPT"))
    monkeypatch.setattr(planner, "urlopen", lambda *a, **kw: pytest.fail("unexpected VLM API"))


def test_scene_accepts_program_spelling_for_initial_spin_once():
    scene = json.loads((full.ROOT / "examples/bounce.json").read_text())
    ball = scene["objects"][0]
    ball["initial_angular_velocity"] = ball.pop("angular_velocity")
    parsed = planner.decode_scene(json.dumps(scene), "旋转", 7)
    assert parsed["objects"][0]["angular_velocity"] == [0, 1, 0.6]
    assert "initial_angular_velocity" not in parsed["objects"][0]
    ball["angular_velocity"] = [0, 0, 0]
    with pytest.raises(ValueError, match="angular_velocity only once"):
        planner.decode_scene(json.dumps(scene), "旋转", 7)


def test_local_worker_sends_image_scene_and_no_key(tmp_path, monkeypatch):
    image = full.ROOT / "inputs/ball.jpg"
    monkeypatch.setenv("OPENAI_API_KEY", "fake-key")
    monkeypatch.setenv("CODE2IMAGE_API_KEY", "fake-vlm-key")

    def run(command, *, env, input, timeout, **options):
        assert "OPENAI_API_KEY" not in env and "CODE2IMAGE_API_KEY" not in env
        assert env["CUDA_VISIBLE_DEVICES"] == "" and env["HF_HUB_OFFLINE"] == "1"
        assert timeout == 300 and command[0] == sys.executable
        job = json.loads(input)
        assert job["image"] == str(image) and job["model"] == str(tmp_path)
        assert "on_contact" in job["instructions"] and job["prompt"] == "落球"
        Path(job["result"]).write_text(json.dumps({"text": "pass", "usage": {"output_tokens": 1}}))

    monkeypatch.setattr(vlm_worker.subprocess, "run", run)
    code, info = vlm_worker.complete("on_contact", "落球", image=image, model=str(tmp_path),
                                     python=sys.executable, device="", seed=7, timeout=300)
    assert code == "pass" and info["api"] == "transformers"
    assert info["usage"]["output_tokens"] == 1


def test_local_vlm_repairs_bad_target_with_original_image(tmp_path, monkeypatch):
    image = full.ROOT / "inputs/ball.jpg"
    requests = []

    def answer(instructions, prompt, **kwargs):
        requests.append(prompt)
        assert kwargs["image"] == image and kwargs["device"] == ""
        assert kwargs["python"] == sys.executable and kwargs["timeout"] == 900
        target = "table" if len(requests) == 1 else "basketball"
        return f"at(1, torque('{target}', [0, 0.1, 0], 0.2))", {"model": "test-vlm"}

    def render(*args, program, **kwargs):
        assert program.timed[0][1].target == "basketball"

    monkeypatch.setattr(vlm_worker, "complete", answer)
    monkeypatch.setattr(baseline, "run", render)
    main(["baseline", "--coding-agent", "vlm", "--vlm-python", sys.executable,
          "--devices", "", "--draft-only", "--image", str(image), "--prompt", "一秒后让球旋转",
          "--scene", str(full.ROOT / "examples/bounce.json"), "--out", str(tmp_path)])
    original, repair = requests
    assert original in repair and "cannot control static body 'table'" in repair
    usage = json.loads((tmp_path / "bounce/program.usage.json").read_text())
    failed, success = usage["attempts"]
    assert failed["validation_error"] in repair and "validation_error" not in success


def test_program_only_starts_local_vlm_after_registration(tmp_path, monkeypatch):
    calls = []

    @contextmanager
    def server(args, name, command, devices, port):
        assert name == "planner" and devices == ["4", "5"]
        assert "--model-path" in command and "my-vlm" in command
        calls.append("start")
        yield "http://internal"
        calls.append("end")

    def answer(instructions, prompt, **kwargs):
        assert calls == ["start"]
        assert kwargs["base_url"] == "http://internal/v1" and kwargs["model"] == "scene-planner"
        assert kwargs["image"] == full.ROOT / "inputs/ball.jpg"
        assert "gaussian_bindings" in json.loads(prompt)
        return "pass", {"model": "scene-planner", "usage": {}}

    def render(*args, program, clouds, **kwargs):
        assert program.source.strip() == "pass" and len(clouds) == 2
        assert calls == ["start", "end"]
        calls.append("render")

    monkeypatch.setattr(baseline, "local_service", server)
    monkeypatch.setattr(planner, "complete", answer)
    monkeypatch.setattr(baseline, "run", render)
    main(["baseline", "--coding-agent", "vlm", "--image", str(full.ROOT / "inputs/ball.jpg"),
          "--scene", str(full.ROOT / "examples/bounce.json"), "--planner-model", "my-vlm",
          "--devices", "4,5,6,7", "--planner-tp", "2", "--draft-only", "--out", str(tmp_path)])
    assert calls == ["start", "end", "render"]
    info = json.loads((tmp_path / "bounce/program.usage.json").read_text())
    assert info["image_conditioned"] and info["model"] == "my-vlm"


def test_gpt_can_opt_in_to_image_for_supplied_scene(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    image = full.ROOT / "inputs/ball.jpg"
    seen = []

    def answer(self, instructions, text, **kwargs):
        seen.append(kwargs["image"])
        return "pass", {"model": self.model, "effort": self.effort, "api": self.api}

    monkeypatch.setattr(gpt.Client, "complete", answer)
    monkeypatch.setattr(baseline, "run", lambda *a, **kw: None)
    for extra in ([], ["--coding-image"]):
        main(["baseline", "--coding-agent", "--scene", str(full.ROOT / "examples/bounce.json"),
              "--image", str(image), "--draft-only", "--devices", "", "--out", str(tmp_path), *extra])
    assert seen == [None, image]
