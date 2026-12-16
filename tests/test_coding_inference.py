"""Exercise GPT planning, program repair and offline replay with real CPU rendering."""

import io
import json
from pathlib import Path
from urllib.request import OpenerDirector

import numpy as np
import pytest

from code2image.__main__ import main


def test_coding_agent_repairs_and_replays_second_contact_impulse(tmp_path, monkeypatch):
    prompt = "篮球第二次触桌后才向右施加冲量"
    key = "fake-key-for-coding-inference"
    base_url = "http://127.0.0.1:12345/v1"
    monkeypatch.delenv("PLANNER_MODEL", raising=False)
    monkeypatch.delenv("PLANNER_URL", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", key)
    monkeypatch.setenv("OPENAI_BASE_URL", base_url)
    scene = Path(__file__).resolve().parents[1] / "examples/bounce.json"
    program = """initial_velocity('basketball', [0,0,0])
initial_angular_velocity('basketball', [0,0,0])
on_contact('basketball','table',2,impulse('basketball',[0.12,0,0]))"""
    replies = [scene.read_text(), "import os", program]
    requests = []

    def respond(self, req, data=None, timeout=None):
        assert req.full_url == base_url + "/responses"
        assert req.get_method() == "POST"
        assert req.get_header("Authorization") == f"Bearer {key}"
        body = json.loads(req.data)
        assert body["model"] == "gpt-6.2-sol"
        assert body["reasoning"]["effort"] == "medium"
        requests.append(body)
        reply = {
            "id": f"resp_{len(requests)}", "object": "response", "status": "completed",
            "output": [
                {"type": "reasoning", "id": "rs_1", "summary": []},
                {"type": "message", "role": "assistant", "status": "completed",
                 "content": [{"type": "output_text", "text": replies.pop(0), "annotations": []}]},
            ],
        }
        return io.BytesIO(json.dumps(reply).encode())

    monkeypatch.setattr(OpenerDirector, "open", respond)
    out = tmp_path / "out"
    main(["baseline", "--coding-agent", "gpt6.2-sol-medium", "--prompt", prompt,
          "--devices", "", "--draft-only", "--samples", "32", "--out", str(out)])
    assert len(requests) == 3
    assert prompt in requests[0]["input"][0]["content"]
    assert "basketball" in requests[1]["input"][0]["content"]
    assert "import os" in requests[2]["input"][0]["content"]
    shot = out / "prompt"
    source = shot / "program.py"
    assert source.read_text().strip() == program
    saved_scene = json.loads((shot / "scene.json").read_text())
    dt = 1 / (saved_scene["fps"] * saved_scene["substeps"])
    contacts = json.loads((shot / "contacts.json").read_text())
    events = json.loads((shot / "program.events.json").read_text())
    impulse, = [event for event in events if event["action"] == "impulse"]
    assert impulse["target"] == "basketball"
    assert impulse["time"] == pytest.approx(contacts[1]["time"] + dt)
    draft = shot / "hybrid.mp4"
    assert draft.stat().st_size > 0
    request = json.loads((shot / "final.request.json").read_text())
    assert request["prompt"].endswith(prompt)
    assert request["conditions"][0]["uri"] == draft.as_uri()
    assert all(key.encode() not in file.read_bytes() for file in out.rglob("*") if file.is_file())

    monkeypatch.delenv("OPENAI_API_KEY")
    replay = tmp_path / "replay"
    main(["run", str(shot / "scene.json"), "--program", str(source),
          "--samples", "32", "--out", str(replay)])
    with np.load(shot / "trajectory.npz") as original, np.load(replay / "trajectory.npz") as local:
        x = original["positions"][:, 0, 0]
        after = original["times"] > impulse["time"]
        np.testing.assert_allclose(x[~after], x[0], rtol=0, atol=1e-10)
        assert x[after][0] > x[0]
        for name in original.files:
            np.testing.assert_array_equal(local[name], original[name])
