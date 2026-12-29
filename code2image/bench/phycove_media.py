"""Decode checks and time-aligned comparison grids for PhyCoVE."""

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


def compare(panels: list[tuple[str, Path]], output: Path, *, columns: int | None = None) -> None:
    """Stack the first four seconds in row-major order, with a title above each panel."""
    count = len(panels)
    labels = [" ".join(label.split()) for label, _ in panels]
    valid_labels = all(labels) and len(set(labels)) == count
    if columns is None:
        if not 2 <= count <= 5 or not valid_labels:
            raise ValueError("Expected 2–5 panels with distinct nonempty labels")
        columns = count
    elif columns != 3 or count not in (3, 6, 9) or not valid_labels:
        raise ValueError("Expected 3 columns and 3, 6 or 9 panels with distinct nonempty labels")
    if any(path.resolve() == output.resolve() for _, path in panels):
        raise ValueError("Comparison output cannot replace a panel")
    width, height = 448, 252
    headers = [Image.new("RGB", (columns * width, 38), "#101827") for _ in range(count // columns)]
    inputs, filters = [], []
    for i, (label, (_, path)) in enumerate(zip(labels, panels)):
        row, column = divmod(i, columns)
        draw = ImageDraw.Draw(headers[row])
        font = ImageFont.load_default(size=19)
        length = draw.textlength(label, font=font)
        if length > width - 20:
            font = ImageFont.load_default(size=max(1, int(19 * (width - 20) / length)))
        draw.text((column * width + width // 2, 19), label, anchor="mm", font=font, fill="#f8fafc")
        inputs.extend(["-threads", "2", "-i", path])
        filters.append(
            f"[{i}:v:0]setpts=PTS-STARTPTS,fps=24,"
            f"scale=w='2*trunc(min({width},{height}*dar)/2)':"
            f"h='2*trunc(min({height},{width}/dar)/2)',setsar=1,format=yuv420p,"
            f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2[p{i}]"
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        video = Path(tmp) / "comparison.mp4"
        stack = ""
        for row, header in enumerate(headers):
            title = Path(tmp) / f"header{row}.png"
            header.save(title)
            inputs.extend(["-loop", "1", "-framerate", "24", "-i", title])
            cells = "".join(f"[p{row * columns + col}]" for col in range(columns))
            filters.append(f"{cells}hstack=inputs={columns}:shortest=1[row{row}]")
            filters.append(f"[{count + row}:v:0]format=yuv420p,setsar=1[header{row}]")
            stack += f"[header{row}][row{row}]"
        filters.append(f"{stack}vstack=inputs={2 * len(headers)}:shortest=1[out]")
        result = _ffmpeg(*inputs,
                         "-filter_complex_threads", "2", "-filter_complex", ";".join(filters),
                         "-map", "[out]", "-an", "-frames:v", "96", "-c:v", "libx264",
                         "-threads", "2", "-crf", "17", "-pix_fmt", "yuv420p",
                         "-movflags", "+faststart", "-progress", "pipe:1", video)
        if "frame=96" not in result.splitlines():
            raise ValueError("At least one comparison panel is shorter than 96 frames")
        video.replace(output)
