"""Synchronized source and counterfactual videos with a shared edit title."""

from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont


_WIDTH, _HEIGHT = 1920, 540
_GAP = 8
_PANEL = (_WIDTH - _GAP) // 2
_BACKGROUND = "101827"


def _font(size):
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf", size)
    except OSError:
        return ImageFont.load_default(size=size)


def _header(title, path, labels=("SOURCE", "EDIT")):
    # Render once so FFmpeg needs neither drawtext nor a font configuration.
    image = Image.new("RGB", (_WIDTH, 100), "#" + _BACKGROUND)
    draw = ImageDraw.Draw(image)
    title = " ".join(title.split())
    font = _font(34)
    width = draw.textlength(title, font=font)
    if width > _WIDTH - 80:
        font = _font(max(1, int(34 * (_WIDTH - 80) / width)))
    draw.text((_WIDTH // 2, 31), title, font=font, fill="#F8FAFC", anchor="mm")
    label_font = _font(23)
    for x, label, color in ((0, labels[0], "#BFD4F8"), (_PANEL + _GAP, labels[1], "#66E2C4")):
        draw.text((x + _PANEL // 2, 73), label, font=label_font, fill=color, anchor="mm")
        draw.rectangle((x, 96, x + _PANEL - 1, 99), fill=color)
    image.save(path)


def make_comparison(source: Path, target: Path, output: Path, *,
                    title: str, fps: int, frames: int, labels=("SOURCE", "EDIT")) -> None:
    """Align both clips at time zero and show up to frames on their common timeline."""
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        header = Path(tmp) / "header.png"
        video = Path(tmp) / "comparison.mp4"
        _header(title, header, labels)
        # Fit each full display rectangle, including any non-square pixel aspect.
        panel = (
            f"setpts=PTS-STARTPTS,fps={fps},"
            f"scale=w='2*trunc(min({_PANEL},{_HEIGHT}*dar)/2)':"
            f"h='2*trunc(min({_HEIGHT},{_PANEL}/dar)/2)',setsar=1,format=yuv420p,"
            f"pad={_PANEL}:{_HEIGHT}:(ow-iw)/2:(oh-ih)/2:color=0x{_BACKGROUND}"
        )
        filters = (
            f"[0:v:0]{panel},pad=iw+{_GAP}:ih:0:0:color=0x{_BACKGROUND}[source];"
            f"[1:v:0]{panel}[edit];"
            "[source][edit]hstack=inputs=2:shortest=1[row];"
            "[2:v:0]format=yuv420p,setsar=1[header];"
            "[header][row]vstack=inputs=2:shortest=1[out]"
        )
        subprocess.run([
            imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-hide_banner", "-loglevel", "error",
            "-threads", "2", "-i", source, "-threads", "2", "-i", target,
            "-loop", "1", "-framerate", str(fps), "-i", header,
            "-filter_complex_threads", "2", "-filter_complex", filters, "-map", "[out]",
            "-an", "-frames:v", str(frames), "-c:v", "libx264", "-threads", "2",
            "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart", video,
        ], check=True)
        video.replace(output)
