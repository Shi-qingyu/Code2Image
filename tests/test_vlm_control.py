"""Exercise image-based planning and programming with only the VLM endpoint mocked."""

import base64
import io
import json
from pathlib import Path

import numpy as np
import pytest

from code2image import planner
from code2image.__main__ import main
from code2image.appearance import Cloud
from code2image.dynamic_gaussians import load_dynamic
from code2image.geometry import rotation


def test_vlm_controls_registered_gaussians_on_second_contact(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    image = root / "inputs/ball.jpg"
    plan = (root / "examples/sam3d_ball.json").read_text()
    prompt = "篮球竖直落下，第二次触桌才向右施力"
    program = """initial_velocity('basketball',[0,0,0])
initial_angular_velocity('basketball',[0,0,0])
on_contact('basketball','table',2,impulse('basketball',[0.12,0,0]))"""
    raw = tmp_path / "synthetic_camera_cloud.npz"
    out = tmp_path / "out"
    # Opposite pairs keep the centroid at the rigid origin even as the ball spins.
    np.savez(raw, means=np.vstack([np.eye(3), -np.eye(3)]),
             covariances=np.tile(np.diag([.12, .10, .08]), (6, 1, 1)),
             colors=np.tile([1, .3, .1], (6, 1)), opacities=np.ones(6))

    messages = []

    def chat(req, timeout):
        assert req.full_url == "http://vlm/v1/chat/completions"
        assert req.get_method() == "POST"
        assert req.get_header("Authorization") is None
        body = json.loads(req.data)
        assert body["model"] == "test-vlm"
        text, picture = body["messages"][-1]["content"]
        assert text["type"] == "text" and picture["type"] == "image_url"
        assert base64.b64decode(picture["image_url"]["url"].split(",")[1]) == image.read_bytes()
        messages.append(text["text"])
        response = plan if len(messages) == 1 else program
        return io.BytesIO(json.dumps({"choices": [{"message": {"content": response}}]}).encode())

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("CODE2IMAGE_API_KEY", raising=False)
    monkeypatch.setattr(planner, "urlopen", chat)
    main(["full", "--coding-agent", "vlm", "--planner-url", "http://vlm/v1",
          "--planner-model", "test-vlm", "--image", str(image), "--prompt", prompt,
          "--devices", "", "--draft-only", "--samples", "32",
          "--sam3d-cloud", f"basketball={raw}", "--out", str(out)])

    planning, coding = messages
    assert planning == prompt
    assert all(path not in coding for path in (str(tmp_path), str(root), image.name, ".npz"))
    inputs = json.loads(coding)
    scene = json.loads((out / "scene.json").read_text())
    assert inputs["prompt"] == prompt
    assert inputs["objects"] == scene["objects"]
    assert inputs["control_targets"] == ["basketball"]
    assert inputs["static_observers"] == ["table"]
    bindings = inputs["gaussian_bindings"]
    assert set(bindings) == {"basketball", "table"}
    for binding in bindings.values():
        assert {"count", "local_bounds_m", "mean_rgb"} <= binding.keys()
    record = json.loads((out / "registration.json").read_text())["objects"]["basketball"]
    local = Cloud.load(Path(record["asset"]))
    ball = bindings["basketball"]
    assert ball["count"] == len(local.means) == 6
    extent = 2 * np.sqrt(np.diagonal(local.covariances, axis1=1, axis2=2))
    bounds = [(local.means - extent).min(0), (local.means + extent).max(0)]
    np.testing.assert_allclose(ball["local_bounds_m"], bounds, atol=1e-6)
    np.testing.assert_allclose(ball["mean_rgb"], local.colors.mean(0), atol=1e-6)

    assert (out / "program.py").read_text().strip() == program
    assert (out / "hybrid.mp4").stat().st_size > 0
    events = json.loads((out / "program.events.json").read_text())
    contacts = json.loads((out / "contacts.json").read_text())
    impulse, = [event for event in events if event["action"] == "impulse"]
    assert impulse["target"] == "basketball"
    dt = 1 / (scene["fps"] * scene["substeps"])
    assert impulse["time"] == pytest.approx(contacts[1]["time"] + dt)

    dynamic = load_dynamic(out / "dynamic_gaussians.npz")
    with np.load(out / "trajectory.npz") as trajectory:
        index = trajectory["ids"].tolist().index("basketball")
        positions = trajectory["positions"][:, index]
        rotations = trajectory["rotations"][:, index]
        after = trajectory["times"] > impulse["time"]
    np.testing.assert_allclose(positions[~after, 0], positions[0, 0], rtol=0, atol=1e-10)
    assert positions[after, 0][0] > positions[0, 0]
    table = dynamic.frame(0, "table")
    assert bindings["table"]["count"] == len(table.means) > 0
    for i, (pos, quat) in enumerate(zip(positions, rotations, strict=True)):
        world = dynamic.frame(i, "basketball")
        rot = rotation(quat)
        np.testing.assert_allclose(world.means, local.means @ rot.T + pos, atol=1e-6)
        np.testing.assert_allclose(world.covariances, rot @ local.covariances @ rot.T, atol=1e-8)
        np.testing.assert_array_equal(dynamic.frame(i, "table").means, table.means)
