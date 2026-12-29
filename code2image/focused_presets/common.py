"""Shared validation and BGR frame I/O for the calibrated drafts."""

import json
import math
import subprocess
from contextlib import contextmanager
from pathlib import Path

FPS = 24
FRAMES = 96
SIZE = (640, 360)


def read(path: Path):
    return json.loads(path.read_text("utf-8"))


def positive(value, field: str, *, allow_zero=False):
    if (
        isinstance(value, bool)
        or not isinstance(value, (float, int))
        or not math.isfinite(value)
        or value < 0
        or (not value and not allow_zero)
    ):
        raise ValueError(f"Invalid {field}: {value!r}")
    return float(value)


def source_frame(source: Path, index: int):
    import cv2

    path = source / "frames" / f"{index:05d}.png"
    if not path.is_file():
        raise FileNotFoundError(path)
    im = cv2.imread(str(path))
    if im is None or im.shape != (720, 1280, 3):
        raise ValueError(f"Expected a 1280x720 source frame at {path}")
    return im


@contextmanager
def writer(path: Path):
    """Use the calibrated BGR stream and x264 encoding for either clip."""
    import imageio_ffmpeg
    import numpy as np

    width, height = SIZE
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(FPS),
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "3",
        "-crf",
        "14",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
        count = 0

        def write(frame):
            nonlocal count
            if frame.shape != (height, width, 3) or frame.dtype != np.uint8:
                raise ValueError(f"Invalid BGR frame {count} for {path}")
            process.stdin.write(frame.tobytes())
            count += 1

        yield write
        process.stdin.close()
        if process.wait() or count != FRAMES:
            raise RuntimeError(f"Encoding {path} failed after {count} frames")
