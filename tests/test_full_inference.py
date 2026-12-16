"""Run both worker processes and the real rigid renderer, replacing only the models."""

import base64
import io
import json
import sys

import imageio_ffmpeg
import numpy as np
from PIL import Image
import pytest

from code2image import gpt, planner, segmentation
from code2image.__main__ import main
from code2image.bench import h3


SEGMENT = """
import json, os, sys
from pathlib import Path
from PIL import Image

job = json.load(sys.stdin)
assert os.environ["CUDA_VISIBLE_DEVICES"] == "3"
assert job["model"] == "test-sam"
(box, dest), = job["items"]
assert box == [64, 36, 96, 54]
with Image.open(job["image"]) as src:
    mask = Image.new("L", src.size)
mask.paste(1, tuple(map(int, box)))
mask.save(dest)
with Path(os.environ["STAGE_LOG"]).open("a") as log:
    print("segment", file=log)
"""


RECONSTRUCT = """
import os
from pathlib import Path
from itertools import product
from types import SimpleNamespace
import numpy as np

class Tensor:
    def __init__(self, values):
        self.data = np.asarray(values, dtype=np.float32)
    def detach(self): return self
    def float(self): return self
    def cpu(self): return self
    def numpy(self): return self.data

class Inference:
    def __init__(self, config_file, compile):
        assert Path(config_file).read_text() == "test-config"
        assert os.environ["CUDA_VISIBLE_DEVICES"] == "3"

    def __call__(self, image, mask, seed):
        assert image.shape == (90, 160, 3) and seed == 17
        assert mask.dtype == bool and mask.sum() == 32 * 18
        assert mask[36:54, 64:96].all()
        with Path(os.environ["STAGE_LOG"]).open("a") as log:
            print("reconstruct", file=log)
        gs = SimpleNamespace(get_xyz=Tensor(list(product([-1, 1], repeat=3))),
                             get_rotation=Tensor([[1, 0, 0, 0]] * 8),
                             get_scaling=Tensor([[.35] * 3] * 8),
                             get_features=Tensor([[[2, -2, -2]]] * 8),
                             get_opacity=Tensor([[1]] * 8))
        return dict(gs=gs, rotation=Tensor([[1, 0, 0, 0]]),
                    translation=Tensor([[0, 0, 3]]), scale=Tensor([[1, 1, 1]]))
"""


@pytest.mark.parametrize("command", ["baseline", "full", "gpt"])
def test_full_inference_from_image_to_h3_video(tmp_path, monkeypatch, command):
    image = tmp_path / "input ball.png"
    Image.new("RGB", (160, 90), "white").save(image)
    prompt = "篮球落到桌面后弹起。"
    out = tmp_path / "run"
    shot = out / "prompt" if command == "baseline" else out
    draft = shot / "hybrid.mp4"
    final = shot / "final.mp4"
    stages = tmp_path / "events"
    monkeypatch.setenv("STAGE_LOG", str(stages))
    worker = tmp_path / "sam.py"
    worker.write_text(SEGMENT)
    monkeypatch.setattr(segmentation, "__file__", str(worker))
    (tmp_path / "notebook").mkdir()
    (tmp_path / "notebook/inference.py").write_text(RECONSTRUCT)
    config = tmp_path / "pipeline.yaml"
    config.write_text("test-config")

    def plan():
        stages.write_text("plan\n")
        return {"camera": {"eye": [0, -3, 1], "target": [0, 0, 1]}, "objects": [
            {"id": "ball", "material": "rubber", "position": [0, 0, 1.2],
             "bbox_2d": [400, 400, 600, 600], "gaussians": [{"scale": [.1] * 3}]},
            {"id": "table", "static": True, "position": [0, 0, .5],
             "gaussians": [{"scale": [1, 1, .03]}]},
        ]}

    def chat(req, timeout):
        assert req.full_url == "http://planner/v1/chat/completions"
        body = json.loads(req.data)
        assert body["model"] == "test-vlm" and body["seed"] == 17
        text, picture = body["messages"][-1]["content"]
        assert text["text"] == prompt
        assert base64.b64decode(picture["image_url"]["url"].split(",")[1]) == image.read_bytes()
        reply = {"choices": [{"message": {"content": json.dumps(plan())}}]}
        return io.BytesIO(json.dumps(reply).encode())

    def complete(client, instructions, text, *, image=None):
        info = {"model": client.model, "effort": client.effort, "api": client.api, "usage": {}}
        assert image.name == "input ball.png"
        if text == prompt:
            assert "bbox_2d" in instructions
            return json.dumps(plan()), info
        assert (out / "registration.json").exists()
        registered = json.loads(text)
        assert registered["objects"][0]["position"] == pytest.approx([0, 0, 1])
        assert registered["prompt"] == prompt and "on_contact" in instructions
        with stages.open("a") as log:
            print("code", file=log)
        return "on_contact('ball','table',1,impulse('ball',[0.04,0,0]))", info

    def video(req, timeout):
        endpoint = "http://h3/v1/videos"
        assert not final.exists()
        with stages.open("a") as log:
            print(req.get_method(), req.full_url, file=log)
        if req.full_url == endpoint:
            assert draft.is_file()
            body = json.loads(req.data)
            assert body == json.loads((shot / "final.request.json").read_text())
            assert body["task"] == "ref2va" and body["model"] == "test-h3"
            assert body["seed"] == 17 and body["seconds"] == 4
            assert body["prompt"].endswith(prompt)
            assert body["conditions"] == [
                {"type": "image", "role": "reference", "uri": image.as_uri()},
                {"type": "video", "role": "reference", "uri": draft.as_uri()},
            ]
            return io.BytesIO(b'{"id":"job"}')
        if req.full_url == endpoint + "/job":
            return io.BytesIO(b'{"status":"completed"}')
        assert req.full_url == endpoint + "/job/content"
        # Loop back the actual encoded reference to exercise download and publication.
        return io.BytesIO(draft.read_bytes())

    monkeypatch.setattr(planner, "urlopen", chat)
    monkeypatch.setattr(h3, "urlopen", video)
    entry = ["baseline", "--sam3d"] if command == "baseline" else ["full"]
    options = ["--planner-url", "http://planner/v1", "--planner-model", "test-vlm"]
    if command == "gpt":
        for var in ("PLANNER_MODEL", "PLANNER_URL", "OPENAI_BASE_URL"):
            monkeypatch.delenv(var, raising=False)
        monkeypatch.setenv("OPENAI_API_KEY", "test-only")
        monkeypatch.setattr(gpt.Client, "complete", complete)
        options = ["--coding-agent"]
    main([*entry, "--image", str(image), "--prompt", prompt,
          *options,
          "--sam3-model", "test-sam", "--sam3-python", sys.executable,
          "--sam3d-repo", str(tmp_path), "--sam3d-config", str(config),
          "--sam3d-python", sys.executable, "--ref2va-url", "http://h3", "--model", "test-h3",
          "--devices", "3,4", "--seconds", "4", "--seed", "17", "--samples", "32",
          "--out", str(out)])
    if command != "baseline":
        result = json.loads((out / "inference.json").read_text())
        assert result["status"] == "completed"
        assert result["final_video"] == str(final)
        if command == "gpt":
            assert result["coding_model"] == "gpt-6.2-sol"
            assert result["program"] == str(out / "program.py")
            assert json.loads((out / "program.events.json").read_text())[0]["target"] == "ball"
    assert stages.read_text().splitlines() == [
        "plan", "segment", "reconstruct", *(["code"] if command == "gpt" else []),
        "POST http://h3/v1/videos",
        "GET http://h3/v1/videos/job", "GET http://h3/v1/videos/job/content",
    ]
    with Image.open(shot / "masks/mask_000.png") as mask:
        assert mask.getextrema() == (0, 255)
    record = json.loads((shot / "registration.json").read_text())["objects"]["ball"]
    assert record["meters_per_unit"] == pytest.approx(.1)
    with np.load(record["asset"]) as asset:
        np.testing.assert_allclose(np.abs(asset["means"]), .1)
    contacts = json.loads((shot / "contacts.json").read_text())
    assert contacts[0]["time"] == pytest.approx(.275, abs=.002)
    assert not (shot / "final.part.mp4").exists()
    frames = imageio_ffmpeg.read_frames(str(final))
    info = next(frames)
    assert info["fps"] == 24 and info["size"] == (512, 288)
    centers = []
    count = 0
    for buf in frames:
        if count in (0, 6):
            rgb = np.frombuffer(buf, np.uint8).reshape(288, 512, 3)
            y, _ = np.where((rgb[..., 0] > 170) & (rgb[..., 1] < 80))
            assert y.size
            centers.append(y.mean())
        count += 1
    assert count == 100
    assert centers[1] > centers[0] + 20
