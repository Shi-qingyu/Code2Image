"""Sample the same CFR timeline used for rendering and side-by-side playback."""

import base64
from contextlib import suppress
import json
import os
from pathlib import Path
import signal
import subprocess
from tempfile import TemporaryDirectory

import imageio_ffmpeg

from .pair_comparison import make_comparison


def _decode(path, fps):
    return [imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-loglevel", "error", "-xerror",
            "-threads", "2", "-i", str(path), "-map", "0:v:0", "-an",
            "-vf", f"setpts=PTS-STARTPTS,fps={fps}"]


def timeline(path: Path, fps: int, edge: int, samples: int) -> dict:
    # Count after applying the same PTS normalization and fps filter as the gallery.
    lines = subprocess.check_output([
        *_decode(path, fps), "-c:v", "wrapped_avframe", "-fps_mode", "passthrough",
        "-f", "framecrc", "-"], text=True).splitlines()
    header = dict(s[1:].split(": ", 1) for s in lines if s.startswith("#") and ": " in s)
    n = sum(bool(s) and not s.startswith("#") for s in lines)
    if n < 2:
        raise ValueError(f"Too few video frames in {path}")
    w, h = map(int, header["dimensions 0"].split("x"))
    a, b = map(int, header["sar 0"].split("/"))
    aspect = w / h * (a / b if a and b else 1)
    width = max(2, 2 * round(edge * min(1, aspect) / 2))
    height = max(2, 2 * round(edge * min(1, 1 / aspect) / 2))
    k = min(samples, n)
    indices = [round(i * (n - 1) / (k - 1)) for i in range(k)]
    return dict(width=width, height=height, fps=fps, frames=n, indices=indices)


def observations(path: Path, clip: dict) -> list[dict]:
    """Use time-labelled images. No edited targets, simulator state or edit prompts."""
    select = "+".join(f"eq(n,{i})" for i in clip["indices"])
    command = _decode(path, clip["fps"])
    w, h = clip["width"], clip["height"]
    factor = min(1, 512 / max(w, h))
    command[-1] += (f",select='{select}',scale={max(2, round(w * factor))}:"
                    f"{max(2, round(h * factor))}:flags=lanczos,setsar=1")
    content = []
    with TemporaryDirectory() as tmp:
        subprocess.run([*command, "-fps_mode", "passthrough", "-threads", "1",
                        str(Path(tmp) / "%04d.png")], check=True)
        for i, frame in enumerate(clip["indices"], 1):
            png = (Path(tmp) / f"{i:04d}.png").read_bytes()
            url = "data:image/png;base64," + base64.b64encode(png).decode("ascii")
            content.extend([{"type": "text", "text": f"t = {frame / clip['fps']:.6f} seconds"},
                            {"type": "image_url", "image_url": {"url": url}}])
    return content


class SceneError(ValueError):
    """An invalid program or a failure while seeking its time function."""


def check_renderer(node: str, runtime: Path, timeout: int):
    """Exercise the actual sandbox, WebGL2, Three.js and encoder before GPU startup."""
    html = """<!doctype html><html><body><script type="module">
      import * as THREE from './three.module.js';
      const renderer = new THREE.WebGLRenderer({preserveDrawingBuffer: true});
      renderer.setSize(64, 64);
      document.body.appendChild(renderer.domElement);
      window.__VISION2CODE_SET_TIME__ = () => { renderer.clear(); };
      window.__VISION2CODE_READY__ = true;
    </script></body></html>"""
    clip = dict(width=64, height=64, fps=24, frames=1)
    with TemporaryDirectory() as tmp:
        render(html, clip, Path(tmp) / "probe.mp4", node=node, runtime=runtime, timeout=timeout)


def render(html: str, clip: dict, output: Path, *, node: str, runtime: Path, timeout: int):
    """Render untrusted HTML only in Chromium. Stream frames, never cache input pixels."""
    env = {"PATH": os.environ["PATH"], "PLAYWRIGHT_BROWSERS_PATH": str(runtime / "browsers"),
           "LANG": "C.UTF-8", "CUDA_VISIBLE_DEVICES": ""}
    if libs := os.getenv("CODINGDINO_BROWSER_LIBS"):
        env["CODINGDINO_BROWSER_LIBS"] = str(Path(libs).expanduser().resolve())
    driver = Path(__file__).with_name("codingdino_render.mjs")
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    with TemporaryDirectory(dir=output.parent) as tmp:
        target = Path(tmp) / "render.mp4"
        encode = [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-xerror",
                  "-f", "image2pipe", "-framerate", str(clip["fps"]), "-c:v", "png",
                  "-threads", "2", "-i", "pipe:0", "-an", "-c:v", "libx264", "-threads", "2",
                  "-crf", "16", "-preset", "fast", "-pix_fmt", "yuv420p", "-movflags",
                  "+faststart", "-progress", str(Path(tmp) / "progress"), str(target)]
        log = Path(tmp) / "encoder.log"
        with log.open("wb") as stderr, subprocess.Popen(encode, stdin=subprocess.PIPE,
                                                        stderr=stderr) as encoder:
            with subprocess.Popen([node, str(driver), str(runtime)], stdin=subprocess.PIPE,
                                  stdout=encoder.stdin, stderr=subprocess.PIPE, env=env,
                                  start_new_session=True) as browser:
                # Close the parent's write descriptor. The driver owns the PNG stream.
                encoder.stdin.close()
                encoder.stdin = None
                try:
                    job = dict(clip, html=html, timeout=timeout)
                    _, errors = browser.communicate(json.dumps(job).encode(), timeout=timeout + 10)
                except BaseException as exc:
                    with suppress(ProcessLookupError):
                        os.killpg(browser.pid, signal.SIGKILL)
                    if isinstance(exc, subprocess.TimeoutExpired):
                        raise SceneError(f"Rendering timed out after {timeout} seconds") from exc
                    raise
            encoder.wait()
            if browser.returncode:
                detail = errors.decode(errors="replace").strip()
                if ("browserType.launch" in detail or "Cannot find module" in detail
                        or "CODINGDINO_BROWSER_LIBS" in detail):
                    raise RuntimeError(detail)
                raise SceneError(detail[:2000] or f"Browser exited with {browser.returncode}")
            if encoder.returncode:
                raise RuntimeError(log.read_text(errors="replace")[:1200])
            progress = (Path(tmp) / "progress").read_text()
            counts = [int(x.split("=")[1]) for x in progress.splitlines() if x.startswith("frame=")]
            if not counts or counts[-1] != clip["frames"]:
                raise SceneError(f"Renderer did not produce all {clip['frames']} frames")
        target.replace(output)


def previews(source, folder, title, clip):
    comparison = folder / "comparison.mp4"
    make_comparison(source, folder / "render.mp4", comparison, title=title, fps=clip["fps"],
                    frames=clip["frames"], labels=("SOURCE", "CODINGDINO"))
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-v", "error", "-y",
                    "-ss", str(clip["frames"] // 2 / clip["fps"]), "-i", comparison,
                    "-frames:v", "1", "-vf", "scale=960:-2", "-threads", "1",
                    "-q:v", "3", folder / "poster.jpg"], check=True)
