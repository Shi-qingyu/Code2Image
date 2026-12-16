import io
import json
from types import SimpleNamespace

import pytest

from code2image.bench import h3, inference


SERVER = "http://127.0.0.1:30010"
PARAMS = dict(model="MiniMaxAI/MiniMax-H3", caption="球从桌面上弹起。", seed=7, seconds=5, steps=50)


def test_h3_mixed_reference_request(monkeypatch, tmp_path):
    picture = tmp_path / "原图 1.jpg"
    draft = tmp_path / "hybrid.mp4"
    output = tmp_path / "final.mp4"
    picture.write_bytes(b"picture")
    draft.write_bytes(b"draft")
    params = dict(PARAMS, reference=draft, image_reference=picture)
    replies = iter([b'{"id":"vid_1"}', b'{"status":"completed"}', b"video"])
    submissions = []

    def request(req, timeout):
        if req.data:
            submissions.append(json.loads(req.data))
        return io.BytesIO(next(replies))

    monkeypatch.setattr(h3, "urlopen", request)
    inference.generate_video(SimpleNamespace(request_timeout=60), SERVER, output, params)
    saved = json.loads(output.with_suffix(".request.json").read_text(encoding="utf-8"))
    assert submissions == [saved]
    assert saved["task"] == "ref2va"
    assert saved["conditions"] == [
        {"role": "reference", "type": "image", "uri": picture.as_uri()},
        {"role": "reference", "type": "video", "uri": draft.as_uri()},
    ]
    assert "<Picture 1>" in saved["prompt"] and "<Video 1>" in saved["prompt"]
    assert saved["prompt"].endswith(PARAMS["caption"])
    assert output.read_bytes() == b"video"


def test_h3_image_only_dry_run_and_missing_file(monkeypatch, tmp_path):
    picture = tmp_path / "missing.png"
    preview = h3.payload(**PARAMS, image_reference=picture)
    assert preview["task"] == "ref2va"
    assert preview["conditions"] == [
        {"role": "reference", "type": "image", "uri": picture.as_uri()}
    ]
    assert "<Picture 1>" in preview["prompt"] and "<Video" not in preview["prompt"]
    draft = tmp_path / "draft.mp4"
    draft.touch()
    monkeypatch.setattr(h3, "urlopen", lambda *a, **kw: pytest.fail("unexpected H3 request"))
    with pytest.raises(FileNotFoundError, match="missing.png"):
        h3.generate(SERVER, **PARAMS, image_reference=picture, reference=draft,
                    output=tmp_path / "final.mp4")
