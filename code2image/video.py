"""Stream RGB drafts to H.264. Keep labels out of model inputs."""

from contextlib import contextmanager
from pathlib import Path
import subprocess

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont


@contextmanager
def video_writer(path: Path, width, height, fps):
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps),
        "-i", "-", "-an", "-c:v", "libx264", "-threads", "2", "-preset", "fast",
        "-crf", "15", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as ffmpeg:
        def write(frame):
            if frame.shape != (height, width, 3) or frame.dtype != np.uint8:
                raise ValueError("expected an H×W×3 uint8 frame")
            ffmpeg.stdin.write(frame.tobytes())

        yield write
        ffmpeg.stdin.close()
        if ffmpeg.wait():
            raise RuntimeError(f"video encoding failed for {path}")


class Comparison:
    """A synchronized pair of columns, one row per representation."""

    names = {"sparse": "Sparse Gaussians", "hybrid": "Rigid + dense Gaussians",
             "gray": "Gray mesh", "mesh": "Textured mesh", "translation": "Dense, translation only"}

    def __init__(self, scene, modes):
        self.modes = modes
        self.w = min(480, max(240, scene.width))
        self.h = 2 * round(scene.height * self.w / scene.width / 2)
        self.width = self.w * 2 + 6
        self.height = 48 + (self.h + 4) * len(modes)
        self.font = ImageFont.load_default(size=16)
        self.small = ImageFont.load_default(size=14)

    def compose(self, rows, t):
        canvas = Image.new("RGB", (self.width, self.height), "#080e18")
        draw = ImageDraw.Draw(canvas)
        draw.text((14, 13), "With spin", "#9ce6dc", self.font)
        draw.text((self.w + 20, 13), "Without spin", "#9ce6dc", self.font)
        draw.text((self.width - 14, 13), f"{t:.2f} s", "#a7bbd0", self.font, anchor="ra")
        for i, mode in enumerate(self.modes):
            y = 44 + i * (self.h + 4)
            for col, frame in enumerate(rows[mode]):
                tile = Image.fromarray(frame).resize((self.w, self.h), Image.Resampling.LANCZOS)
                canvas.paste(tile, (col * (self.w + 6), y))
            draw.text((13, y+9), self.names[mode], "#d7e3ef", self.small)
        return np.asarray(canvas)
