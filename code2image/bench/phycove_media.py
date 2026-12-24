"""Decode checks and time-aligned comparison rows for PhyCoVE."""

from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont


def _ffmpeg(*args):
    result = subprocess.run(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-loglevel", "error", "-xerror", *args],
        capture_output=True, text=True,
    )
    if result.returncode:
        raise ValueError(f"FFmpeg failed: {result.stderr.strip()}")
    return result.stdout


def remove_audio(path: Path) -> None:
    """Drop the H3 transport's silent AAC stream without re-encoding video."""
    with TemporaryDirectory(dir=path.parent) as tmp:
        video = Path(tmp) / "video.mp4"
        _ffmpeg("-i", path, "-map", "0:v:0", "-c:v", "copy", "-an", "-movflags", "+faststart", video)
        video.replace(path)


def check_clip(path: Path, *, generated=False) -> dict:
    """Count decoded frames without transferring full-resolution pixels to Python."""
    # framecrc emits stream metadata and one timestamp per decoded frame.
    rows = _ffmpeg("-threads", "2", "-i", path, "-map", "0:v:0", "-c:v", "wrapped_avframe",
                   "-fps_mode", "passthrough", "-f", "framecrc", "-").splitlines()
    header = dict(row[1:].split(": ", 1) for row in rows if row.startswith("#") and ": " in row)
    pts = [int(row.split(",")[2]) for row in rows if row and not row.startswith("#")]
    frames = len(pts)
    if frames < 96 or (not generated and frames != 96):
        raise ValueError(f"{path}: expected {'at least ' if generated else ''}96 frames, got {frames}")
    if header["tb 0"] != "1/24" or pts != list(range(pts[0], pts[0] + frames)):
        raise ValueError(f"{path}: expected a continuous 24 fps clip")
    width, height = map(int, header["dimensions 0"].split("x"))
    # H3 rounds 16:9 to 1344x768. An unspecified pixel aspect means square pixels.
    num, den = map(int, header["sar 0"].split("/"))
    aspect = width / height * (num / den if num else 1)
    if abs(aspect * 9 / 16 - 1) > (0.02 if generated else 0.001):
        raise ValueError(f"{path}: expected 16:9, got {width}x{height}")
    return dict(frames=frames, fps=24, size=[width, height], seconds=frames / 24)


def compare(panels: list[tuple[str, Path]], output: Path) -> None:
    """Stack the first four seconds of each panel without retiming or cropping."""
    count = len(panels)
    labels = [" ".join(label.split()) for label, _ in panels]
    if not 2 <= count <= 5 or not all(labels) or len(set(labels)) != count:
        raise ValueError("Expected 2–5 panels with distinct nonempty labels")
    if any(path.resolve() == output.resolve() for _, path in panels):
        raise ValueError("Comparison output cannot replace a panel")
    width, height = 448, 252
    header = Image.new("RGB", (count * width, 38), "#101827")
    draw = ImageDraw.Draw(header)
    inputs, filters = [], []
    for i, (label, (_, path)) in enumerate(zip(labels, panels)):
        font = ImageFont.load_default(size=19)
        length = draw.textlength(label, font=font)
        if length > width - 20:
            font = ImageFont.load_default(size=max(1, int(19 * (width - 20) / length)))
        draw.text((i * width + width // 2, 19), label, anchor="mm", font=font, fill="#f8fafc")
        inputs.extend(["-threads", "2", "-i", path])
        filters.append(
            f"[{i}:v:0]setpts=PTS-STARTPTS,fps=24,"
            f"scale=w='2*trunc(min({width},{height}*dar)/2)':"
            f"h='2*trunc(min({height},{width}/dar)/2)',setsar=1,format=yuv420p,"
            f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2[p{i}]"
        )
    row = "".join(f"[p{i}]" for i in range(count))
    filters.extend([f"{row}hstack=inputs={count}:shortest=1[row]",
                    f"[{count}:v:0]format=yuv420p,setsar=1[header]",
                    "[header][row]vstack=inputs=2:shortest=1[out]"])
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        title, video = Path(tmp) / "header.png", Path(tmp) / "comparison.mp4"
        header.save(title)
        result = _ffmpeg(*inputs, "-loop", "1", "-framerate", "24", "-i", title,
                         "-filter_complex_threads", "2", "-filter_complex", ";".join(filters),
                         "-map", "[out]", "-an", "-frames:v", "96", "-c:v", "libx264",
                         "-threads", "2", "-crf", "17", "-pix_fmt", "yuv420p",
                         "-movflags", "+faststart", "-progress", "pipe:1", video)
        if "frame=96" not in result.splitlines():
            raise ValueError("At least one comparison panel is shorter than 96 frames")
        video.replace(output)
