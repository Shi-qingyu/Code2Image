"""Single-turn GPT requests over the Responses or Chat Completions API."""

import base64
from http.client import HTTPException
import ipaddress
import json
import math
import mimetypes
import os
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener


DEFAULT_AGENT = "gpt6.2-sol-medium"
DEFAULT_MODEL = "gpt-6.2-sol"
_DEFAULT_URL = "https://api.openai.com/v1"
_ENDPOINTS = {"responses": "/responses", "chat": "/chat/completions"}


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _api_key(name="OPENAI_API_KEY"):
    key = os.environ.get(name, "").strip()
    if not key or not key.isascii() or not key.isprintable() or " " in key:
        raise ValueError(f"Set {name} to a valid API key")
    return key


def _base_url(url):
    if url is None:
        url = os.environ.get("OPENAI_BASE_URL", _DEFAULT_URL)
    try:
        parts = urlsplit(url)
        host = parts.hostname
        if (not host or parts.port == 0 or parts.username is not None
                or any(c in url for c in "?#\\") or not url.isascii()
                or not url.isprintable() or " " in url):
            raise ValueError
        if parts.scheme == "http":
            if host != "localhost" and not ipaddress.ip_address(host).is_loopback:
                raise ValueError
        elif parts.scheme != "https":
            raise ValueError
    except ValueError:
        raise ValueError("Use an HTTPS API base URL without credentials, query or fragment "
                         "(HTTP is allowed on loopback only)") from None
    return url.rstrip("/") + ("" if parts.path.strip("/") else "/v1")


def _image_url(image):
    mime = mimetypes.guess_type(image.name)[0]
    if mime not in ("image/png", "image/jpeg", "image/webp"):
        raise ValueError("Use a PNG, JPEG or WebP reference")
    data = base64.b64encode(image.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{data}"


def _output_text(reply, api):
    if reply.get("error") is not None:
        raise RuntimeError("GPT API returned an error")
    if api == "chat":
        choice = reply["choices"][0]
        message = choice["message"]
        if message.get("refusal"):
            raise RuntimeError("GPT refused the request")
        if choice.get("finish_reason", "stop") != "stop":
            raise RuntimeError("Incomplete GPT completion")
        return message["content"]

    if reply.get("status", "completed") != "completed" or reply.get("incomplete_details"):
        raise RuntimeError("Incomplete or failed GPT response")
    chunks = []
    for item in reply["output"]:
        if item.get("type") != "message" or item.get("role", "assistant") != "assistant":
            continue
        if item.get("status", "completed") != "completed":
            raise RuntimeError("Incomplete GPT message")
        for part in item["content"]:
            if part.get("type") == "refusal":
                raise RuntimeError("GPT refused the request")
            if part.get("type") == "output_text":
                chunks.append(part["text"])
    return "".join(chunks)


class Client:
    def __init__(self, agent=DEFAULT_AGENT, *, base_url=None, api="responses", timeout=180,
                 model=None, effort="medium", key_env="OPENAI_API_KEY"):
        if api not in _ENDPOINTS:
            raise ValueError("GPT API must be 'responses' or 'chat'")
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("GPT timeout must be positive and finite")
        if model is None:
            model = DEFAULT_MODEL if agent == DEFAULT_AGENT else agent
        if not model.strip():
            raise ValueError("Specify a GPT model")
        self.model = model
        self.effort = effort
        self.api = api
        self.timeout = timeout
        self._url = _base_url(base_url) + _ENDPOINTS[api]
        self._key_env = key_env
        _api_key(key_env)  # Fail early without keeping credentials on the client.

    def complete(self, instructions: str, prompt: str, *,
                 image: Path | list[Path] | None = None) -> tuple[str, dict]:
        payload = {"model": self.model}
        content = prompt
        images = image if isinstance(image, list) else ([] if image is None else [image])
        if self.api == "responses":
            if images:
                content = [{"type": "input_text", "text": prompt}]
                content.extend({"type": "input_image", "image_url": _image_url(p)} for p in images)
            payload.update(instructions=instructions, store=False,
                           input=[{"role": "user", "content": content}])
            if self.effort is not None:
                payload["reasoning"] = {"effort": self.effort}
        else:
            if images:
                content = [{"type": "text", "text": prompt}]
                content.extend({"type": "image_url", "image_url": {"url": _image_url(p)}} for p in images)
            payload["messages"] = [{"role": "system", "content": instructions},
                                   {"role": "user", "content": content}]
            if self.effort is not None:
                payload["reasoning_effort"] = self.effort

        request = Request(self._url, data=json.dumps(payload).encode(),
                          headers={"Content-Type": "application/json"})
        request.add_unredirected_header("Authorization", f"Bearer {_api_key(self._key_env)}")
        # Plain HTTP is local only. Keep its bearer token out of environment proxies.
        proxy = ProxyHandler({}) if request.type == "http" else ProxyHandler()
        try:
            with build_opener(_NoRedirect, proxy).open(request, timeout=self.timeout) as response:
                reply = json.load(response)
            text = _output_text(reply, self.api)
            if not isinstance(text, str) or not text.strip():
                raise RuntimeError("GPT returned no text")
        except HTTPError as exc:
            exc.close()
            # Gateways may include credentials or request data in the error body.
            raise RuntimeError(f"GPT request failed (HTTP {exc.code})") from None
        except (OSError, HTTPException) as exc:
            raise RuntimeError(f"GPT request failed ({type(exc).__name__})") from None
        except (ValueError, AttributeError, KeyError, TypeError, IndexError):
            raise RuntimeError("Malformed GPT response") from None
        return text.strip(), {"model": self.model, "effort": self.effort, "api": self.api,
                              "usage": reply.get("usage")}
