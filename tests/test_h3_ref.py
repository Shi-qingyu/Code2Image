import io
import json
from types import SimpleNamespace
from urllib import request
from urllib.response import addinfourl

import pytest

from code2image.bench import h3, inference


SERVER = "http://127.0.0.1:30010"
PARAMS = dict(model="MiniMaxAI/MiniMax-H3", caption="球从桌面上弹起。", seed=7, seconds=5, steps=50)


def test_h3_loopback_bypasses_proxy_from_health_through_download(monkeypatch, tmp_path):
    monkeypatch.setattr(request, "_opener", None)
    monkeypatch.setattr(request, "getproxies", lambda: {"http": "http://proxy.invalid:8080"})
    monkeypatch.setattr(request, "proxy_bypass", lambda host: False)
    replies = iter([b"ok", b'{"id":"1"}', b'{"status":"completed"}', b"video", b"remote"])
    calls = []

    def respond(handler, req):
        calls.append((req.host, req.selector))
        response = addinfourl(io.BytesIO(next(replies)), {}, req.full_url, 200)
        response.msg = "OK"
        return response

    monkeypatch.setattr(request.HTTPHandler, "http_open", respond)
    with inference.open_service_url(SERVER + "/health", timeout=1) as response:
        assert response.status == 200
    h3.generate(SERVER, **PARAMS, output=tmp_path / "clip.mp4")
    assert calls == [("127.0.0.1:30010", path) for path in (
        "/health", "/v1/videos", "/v1/videos/1", "/v1/videos/1/content")]
    with inference.open_service_url("http://remote.invalid/health", timeout=1):
        assert calls[-1] == ("proxy.invalid:8080", "http://remote.invalid/health")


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


@pytest.mark.parametrize("prefix", [None, "", "Custom editing instructions.\n"])
def test_h3_source_and_draft_request(monkeypatch, tmp_path, prefix):
    source = tmp_path / "原片 1.mp4"
    draft = tmp_path / "draft.mp4"
    source.write_bytes(b"source")
    draft.write_bytes(b"draft")
    output = tmp_path / "edited.mp4"
    params = dict(PARAMS, source_reference=source, reference=draft)
    if prefix is not None:
        params["reference_prefix"] = prefix
    replies = iter([b'{"id":"vid_1"}', b'{"status":"completed"}', b"video"])
    submissions = []

    def respond(req, timeout):
        if req.get_method() == "POST":
            assert req.full_url == SERVER + "/v1/videos"
            submissions.append(json.loads(req.data))
        return io.BytesIO(next(replies))

    monkeypatch.setattr(h3, "urlopen", respond)
    inference.generate_video(SimpleNamespace(request_timeout=60), SERVER, output, params)
    saved = json.loads(output.with_suffix(".request.json").read_text(encoding="utf-8"))
    assert submissions == [saved]
    assert saved["task"] == "ref2va"
    assert saved["conditions"] == [
        {"role": "reference", "type": "video", "uri": source.as_uri()},
        {"role": "reference", "type": "video", "uri": draft.as_uri()},
    ]
    if prefix is None:
        assert "<Video 1>" in saved["prompt"] and "<Video 2>" in saved["prompt"]
        prefix = h3.SOURCE_DRAFT_PREFIX
    assert saved["prompt"] == prefix + PARAMS["caption"]
    assert output.read_bytes() == b"video"


def test_h3_source_and_draft_validation(monkeypatch, tmp_path):
    source = tmp_path / "source.mp4"
    draft = tmp_path / "draft.mp4"
    params = dict(PARAMS, source_reference=source, reference=draft)
    assert len(h3.payload(**params)["conditions"]) == 2
    assert h3.payload(**PARAMS, reference=draft)["prompt"] == h3.REFERENCE_PREFIX + PARAMS["caption"]
    with pytest.raises(ValueError, match="distinct draft"):
        h3.payload(**PARAMS, source_reference=source)
    with pytest.raises(ValueError, match="distinct draft"):
        h3.payload(**PARAMS, source_reference=source, reference=source)
    monkeypatch.setattr(h3, "urlopen", lambda *a, **kw: pytest.fail("unexpected H3 request"))
    output = tmp_path / "edited.mp4"
    with pytest.raises(FileNotFoundError, match="source.mp4"):
        h3.generate(SERVER, **params, output=output)
    source.touch()
    with pytest.raises(FileNotFoundError, match="draft.mp4"):
        h3.generate(SERVER, **params, output=output)
    draft.hardlink_to(source)
    with pytest.raises(ValueError, match="distinct draft"):
        h3.generate(SERVER, **params, output=output)
