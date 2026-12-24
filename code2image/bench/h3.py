"""MiniMax-H3 client for SGLang's asynchronous /v1/videos endpoint."""

import json
from pathlib import Path
import time
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request

from ..runtime import open_service_url as urlopen


REFERENCE_PREFIX = (
    "Use <Video 1> as the motion reference. Preserve the timing and trajectories "
    "while rendering the scene described below.\n"
)
SOURCE_DRAFT_PREFIX = (
    "Edit <Video 1>, preserving its object identities, materials, lighting, background "
    "and camera. Follow <Video 2> for the edited trajectories, contact times and "
    "motion, even where they differ from <Video 1>. Ignore the draft's visual style.\n"
)
IMAGE_PREFIX = (
    "Use <Picture 1> for object identity, textures, lighting and background.\n"
)


def payload(model: str, caption: str, seed: int, seconds: int, steps: int,
            reference: Path | None = None, *, image_reference: Path | None = None,
            source_reference: Path | None = None, reference_prefix: str | None = None,
            draft_init: dict | None = None) -> dict:
    """Build a request without requiring reference files to exist during a dry run."""
    if not 4 <= seconds <= 15 or steps < 1:
        raise ValueError("H3 requires 4–15 seconds and a positive step count")
    if draft_init is not None:
        if (reference is None or source_reference is not None or image_reference is not None
                or reference_prefix != "" or steps < 2 or not 0 < draft_init["strength"] < 1):
            raise ValueError("Draft initialization requires one appearance reference, an explicit "
                             "prompt, at least two steps and strength in (0, 1)")
    conditions = []
    prefix = ""
    if image_reference is not None:
        prefix += IMAGE_PREFIX
        conditions.append({"type": "image", "role": "reference",
                           "uri": image_reference.resolve().as_uri()})
    if source_reference is not None:
        if reference is None or source_reference.resolve() == reference.resolve():
            raise ValueError("source_reference requires a distinct draft video in reference")
        conditions.append({"type": "video", "role": "reference",
                           "uri": source_reference.resolve().as_uri()})
    if reference is not None:
        if reference_prefix is None:
            reference_prefix = SOURCE_DRAFT_PREFIX if source_reference is not None else REFERENCE_PREFIX
        prefix += reference_prefix
        conditions.append({"type": "video", "role": "reference",
                           "uri": reference.resolve().as_uri()})
    body = {
        "model": model, "prompt": prefix + caption, "seed": seed,
        "task": "ref2va" if conditions else "t2va", "conditions": conditions,
        "seconds": seconds,
        "target": {"short_edge": 768, "aspect_ratio": "16:9", "duration_seconds": seconds},
        "num_outputs_per_prompt": 1, "num_inference_steps": steps,
        "flow_shift": 12.0, "audio_flow_shift": 3.0,
    }
    if draft_init is not None:
        body["diffusers_kwargs"] = {"code2video_draft_init": draft_init}
    return body


def generate(base_url: str, model: str, caption: str, seed: int, seconds: int,
             steps: int, output: Path, *, reference: Path | None = None,
             image_reference: Path | None = None, source_reference: Path | None = None,
             reference_prefix: str | None = None, draft_init: dict | None = None,
             timeout: float = 3600) -> None:
    """Submit one job, wait for completion and fetch the MP4 on a shared filesystem."""
    body = payload(model, caption, seed, seconds, steps, reference, image_reference=image_reference,
                   source_reference=source_reference, reference_prefix=reference_prefix,
                   draft_init=draft_init)
    for path in (image_reference, source_reference, reference):
        if path is not None and not path.is_file():
            raise FileNotFoundError(path)
    if source_reference is not None and source_reference.samefile(reference):
        raise ValueError("source_reference requires a distinct draft video in reference")
    endpoint = base_url.rstrip("/") + "/v1/videos"
    deadline = time.monotonic() + timeout

    def remaining():
        duration = deadline - time.monotonic()
        if duration <= 0:
            raise TimeoutError(f"H3 exceeded {timeout}s at {endpoint}")
        return duration

    def fetch(url, data=None):
        req = Request(url, data=data, headers={"Content-Type": "application/json"})
        try:
            with urlopen(req, timeout=remaining()) as response:
                return response.read()
        except HTTPError as exc:
            with exc:
                detail = exc.read(2048).decode(errors="replace")
            raise RuntimeError(f"H3 HTTP {exc.code} at {url}: {detail}") from exc

    # A timed-out POST may already have enqueued an expensive generation.
    # Never resubmit it implicitly.
    job = json.loads(fetch(endpoint, json.dumps(body).encode()))
    if not isinstance(job, dict) or not job.get("id"):
        raise RuntimeError(f"H3 returned no video ID: {job}")
    url = endpoint + "/" + quote(job["id"], safe="")
    while True:
        job = json.loads(fetch(url))
        if job.get("status") == "completed":
            break
        if job.get("status") not in {"queued", "in_progress", "running", "processing"}:
            raise RuntimeError(f"H3 job at {url} did not complete: {job}")
        time.sleep(min(1.0, remaining()))

    video = fetch(url + "/content")
    if not video:
        raise RuntimeError(f"Empty video from {url}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(video)
