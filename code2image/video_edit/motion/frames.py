"""Map source RGB images to the same zero-based indices used by the motion arrays."""

from fractions import Fraction
from math import ceil, sqrt
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from ...bench.phycove_media import _ffmpeg


def sample(indices, count):
    indices = sorted(indices)
    if len(indices) <= count:
        return indices
    return [indices[round(i * (len(indices) - 1) / (count - 1))] for i in range(count)]


def _decode(path, video, folder):
    n = video["num_frames"]
    # Get timestamps and original pixels from one decode in presentation order.
    rows = _ffmpeg(
        "-copyts", "-threads", "2", "-i", path, "-map", "0:v:0",
        "-c:v", "wrapped_avframe", "-enc_time_base:v", "demux", "-fps_mode", "passthrough",
        "-frames:v", str(n + 1), "-f", "framecrc", "-",
        "-map", "0:v:0", "-pix_fmt", "rgb24", "-c:v", "png", "-compression_level", "1",
        "-threads", "4", "-fps_mode", "passthrough", "-frames:v", str(n + 1),
        "-start_number", "0", folder / "%08d.png",
    ).splitlines()
    tick = next(Fraction(r.split(": ", 1)[1]) for r in rows if r.startswith("#tb 0:"))
    pts = [int(row.split(",")[2]) for row in rows if row and not row.startswith("#")]
    if len(pts) != n:
        raise ValueError(f"video.num_frames={n}, decoded {len(pts)} frames (limit {n+1})")
    for i, timestamp in enumerate(pts):
        if abs(float((timestamp - pts[0]) * tick) * video["fps"] - i) > .5:
            raise ValueError(f"Source timestamps disagree with video.fps near frame {i}")
    return {i: folder / f"{i:08d}.png" for i in range(n)}


def prepare(path: Path | None, video, folder):
    if path is None:
        return {}
    if path.is_dir():
        paths = sorted(p for p in path.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"})
        if paths and all(p.stem.isdecimal() for p in paths):
            paths.sort(key=lambda p: int(p.stem))
        n = video["num_frames"]
        indices = video.get("sample_indices")
        if indices is None:
            if len(paths) != n:
                raise ValueError("Supply video.sample_indices for a sampled frame directory")
            indices = list(range(n))
        if (not paths or len(paths) != len(indices)
                or any(type(i) is not int or not 0 <= i < n for i in indices)
                or sorted(set(indices)) != indices):
            raise ValueError("Expected one increasing in-range source frame index per image")
        frames = dict(zip(indices, paths, strict=True))
    else:
        frames = _decode(path, video, folder)
    for i, frame in frames.items():
        with Image.open(frame) as img:
            if img.size != (video["width"], video["height"]):
                raise ValueError(f"Frame {i} does not match the motion coordinate system")
    return frames


def montage(frames, indices, video, path):
    columns = ceil(sqrt(len(indices)))
    w, h = video["width"], video["height"]
    ratio = min(416 / w, 320 / h)
    w, h = max(1, round(w * ratio)), max(1, round(h * ratio))
    cell = (max(w, 150), h + 24)
    board = Image.new("RGB", (columns * cell[0], ceil(len(indices) / columns) * cell[1]), "#111827")
    draw = ImageDraw.Draw(board)
    font = ImageFont.load_default(size=15)
    for j, i in enumerate(indices):
        x, y = j % columns * cell[0], j // columns * cell[1]
        draw.text((x + 5, y + 3), f"i={i}   {i/video['fps']:.3f}s", "#ffffff", font)
        with Image.open(frames[i]) as image:
            board.paste(image.convert("RGB").resize((w, h), Image.Resampling.LANCZOS),
                        (x + (cell[0] - w) // 2, y + 24))
    board.save(path, quality=93)
