"""Exercise the GPT transport and parser without contacting an API."""

from email.message import Message
from io import BytesIO
import json
from types import SimpleNamespace
import traceback
from urllib import request
from urllib.response import addinfourl

import pytest

from code2image.gpt import Client, DEFAULT_AGENT


KEY = "unit-test-key"
IMAGE = "data:image/png;base64,YWJj"


@pytest.fixture(autouse=True)
def server(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.setattr(request, "getproxies", lambda: {})
    state = SimpleNamespace(calls=[], code=200, headers=Message(), body={})

    def respond(handler, req):
        state.calls.append(req)
        if isinstance(state.body, Exception):
            raise state.body
        data = state.body if isinstance(state.body, bytes) else json.dumps(state.body).encode()
        response = addinfourl(BytesIO(data), state.headers, req.full_url, state.code)
        response.msg = "gateway"
        return response

    monkeypatch.setattr(request.HTTPSHandler, "https_open", respond)
    monkeypatch.setattr(request.HTTPHandler, "http_open", respond)
    return state


@pytest.fixture
def image(tmp_path):
    path = tmp_path / "test.png"
    path.write_bytes(b"abc")
    return path


def test_responses(server, image):
    usage = {"input_tokens": 23, "output_tokens_details": {"reasoning_tokens": 12}}
    server.body = {"status": "completed", "usage": usage, "output": [
        {"type": "message", "role": "user", "content": [{"type": "output_text", "text": "echo"}]},
        {"type": "reasoning", "summary": [{"type": "summary_text", "text": "hidden"}]},
        {"type": "message", "status": "completed", "content": [
            {"type": "output_text", "text": "a"}, {"type": "output_text", "text": "b"}]},
        {"type": "message", "content": [{"type": "output_text", "text": "c"}]}]}
    client = Client()
    text, info = client.complete("instructions", "图片", image=image)
    assert DEFAULT_AGENT == "gpt6.2-sol-medium"
    assert text == "abc"
    assert info == {"model": "gpt-6.2-sol", "effort": "medium", "api": "responses", "usage": usage}
    assert KEY not in repr(vars(client))
    req, = server.calls
    assert req.full_url == "https://api.openai.com/v1/responses"
    assert req.get_method() == "POST" and req.timeout == 180
    assert req.get_header("Authorization") == f"Bearer {KEY}"
    assert json.loads(req.data) == {
        "model": "gpt-6.2-sol", "instructions": "instructions", "store": False,
        "reasoning": {"effort": "medium"}, "input": [{"role": "user", "content": [
            {"type": "input_text", "text": "图片"}, {"type": "input_image", "image_url": IMAGE}]}]}


def test_chat_and_gateway_override(server, monkeypatch, image):
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:1234/v1/")
    server.body = {"choices": [{"finish_reason": "stop", "message": {
        "reasoning_content": "hidden", "content": "answer"}}], "usage": {"total_tokens": 50}}
    client = Client(api="chat", model=DEFAULT_AGENT, timeout=15)
    text, info = client.complete("system", "question", image=image)
    assert text == "answer"
    assert info == {"model": DEFAULT_AGENT, "effort": "medium", "api": "chat",
                    "usage": {"total_tokens": 50}}
    req, = server.calls
    assert req.full_url == "http://127.0.0.1:1234/v1/chat/completions"
    assert req.timeout == 15
    assert json.loads(req.data) == {
        "model": DEFAULT_AGENT, "reasoning_effort": "medium", "messages": [
            {"role": "system", "content": "system"}, {"role": "user", "content": [
                {"type": "text", "text": "question"},
                {"type": "image_url", "image_url": {"url": IMAGE}}]}]}


@pytest.mark.parametrize("api", ["responses", "chat"])
def test_text_only(server, monkeypatch, api):
    monkeypatch.setenv("OPENAI_BASE_URL", "https://gateway.invalid/prefix")
    server.body = {"choices": [{"message": {"content": "ok"}}], "output": [
        {"type": "message", "content": [{"type": "output_text", "text": "ok"}]}]}
    client = Client("other", base_url="http://[::1]:8080/", api=api)
    text, info = client.complete("instruction", "question")
    assert text == "ok" and info["usage"] is None
    req, = server.calls
    assert req.full_url.startswith("http://[::1]:8080/v1/")
    body = json.loads(req.data)
    assert body["model"] == "other"
    messages = body["input" if api == "responses" else "messages"]
    assert messages[-1] == {"role": "user", "content": "question"}


def test_loopback_http_bypasses_proxies(server, monkeypatch):
    monkeypatch.setattr(request, "getproxies", lambda: {"http": "http://proxy.invalid:80"})
    monkeypatch.setattr(request, "proxy_bypass", lambda host: False)
    server.body = {"choices": [{"message": {"content": "ok"}}]}
    Client(base_url="http://localhost:8080/api/v1", api="chat").complete("s", "q")
    req, = server.calls
    assert req.host == "localhost:8080"
    assert req.selector == "/api/v1/chat/completions"


@pytest.mark.parametrize("url", [
    "", "ftp://localhost", "https://", "http://example.org", "https://user:secret@example.org",
    "https://example.org/?key=secret", "https://example.org/#secret", "https://example.org:abc"])
def test_invalid_base_url(url):
    with pytest.raises(ValueError, match="base URL") as error:
        Client(base_url=url)
    assert "secret" not in str(error.value)


def test_preflight(monkeypatch, server, tmp_path):
    with pytest.raises(ValueError, match="API"):
        Client(api="bad")
    with pytest.raises(ValueError, match="timeout"):
        Client(timeout=0)
    with pytest.raises(ValueError, match="PNG"):
        Client().complete("s", "q", image=tmp_path / "image.txt")
    monkeypatch.delenv("OPENAI_API_KEY")
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        Client()
    assert not server.calls


@pytest.mark.parametrize(("api", "body", "message"), [
    ("responses", b"not JSON", "Malformed"),
    ("responses", {"error": {"message": KEY}}, "error"),
    ("responses", {"status": "incomplete", "output": []}, "Incomplete"),
    ("responses", {"output": [{"type": "message", "status": "incomplete"}]}, "Incomplete"),
    ("responses", {"output": [{"type": "message", "content": [
        {"type": "output_text", "text": "partial"},
        {"type": "refusal", "refusal": KEY}]}]}, "refused"),
    ("responses", {"output": [{"type": "reasoning"}]}, "no text"),
    ("chat", {"choices": [{"finish_reason": "length", "message": {"content": "a"}}]}, "Incomplete"),
    ("chat", {"choices": [{"message": {"refusal": KEY, "content": None}}]}, "refused"),
    ("chat", {"choices": []}, "Malformed"),
])
def test_reject_bad_results(server, api, body, message):
    server.body = body
    with pytest.raises(RuntimeError, match=message) as error:
        Client(api=api).complete("s", "q")
    assert KEY not in str(error.value)
    assert len(server.calls) == 1


@pytest.mark.parametrize("code", [302, 401, 429, 500, None])
def test_no_redirect_retry_or_secret_in_error(server, image, code):
    server.headers["Location"] = "https://elsewhere.invalid/"
    server.code = code
    server.body = {"error": {"message": KEY + IMAGE}} if code else TimeoutError(KEY + IMAGE)
    with pytest.raises(RuntimeError, match=f"HTTP {code}" if code else "TimeoutError") as error:
        Client().complete("s", "q", image=image)
    trace = "".join(traceback.format_exception(error.value))
    assert KEY not in trace and IMAGE not in trace
    assert len(server.calls) == 1
