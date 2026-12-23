"""Source-only video evidence. All indices refer to decoded presentation order."""

from contextlib import closing
from fractions import Fraction
from math import ceil, sqrt
from pathlib import Path
from tempfile import TemporaryDirectory

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..bench.phycove_media import _ffmpeg, check_clip
from ..runtime import write_json


def _sample(frames: list[dict], directory: Path, size: tuple[int, int]) -> list[int]:
    """Combine uniform coverage with entry, fast motion and visibility-change cues."""
    previous = None
    for row in frames:
        with Image.open(directory / f"{row['frame_index']:05d}.png") as image:
            if image.size != size:
                raise ValueError("Source resolution changed during decoding")
            thumbnail = np.asarray(image.resize((160, 90), Image.Resampling.BOX), dtype=np.int16)
        # Keep changes in any RGB channel, suppressing small compression fluctuations.
        delta = np.abs(thumbnail - (thumbnail if previous is None else previous)).max(axis=2)
        delta = np.maximum(delta - 12, 0)
        border = delta.sum() - delta[6:-6, 10:-10].sum()
        row["motion"] = float(delta.mean())
        row["border_motion"] = float(border / delta.size)
        previous = thumbnail

    # Sudden changes in the area moving can indicate occlusion or reappearance.
    motion = np.array([row["motion"] for row in frames])
    changes = np.abs(np.diff(motion, prepend=0))
    selected = {round(i * (len(frames) - 1) / 11) for i in range(12)}
    # An object first entering the shot moves mainly at the border. A later,
    # larger motion across the whole frame should not hide that first glimpse.
    border = np.array([row["border_motion"] for row in frames])
    entry = border * border / (motion + .01)
    for scores, spacing in ((entry, 1), (changes, 2), (motion, 2), (changes, 2)):
        candidates = [i for i, score in enumerate(scores)
                      if score > 0 and all(abs(i - j) >= spacing for j in selected)]
        if candidates:
            selected.add(int(max(candidates, key=scores.__getitem__)))
    return sorted(selected)


def prepare(source: Path, out: Path) -> dict:
    """Decode to an empty stage directory without dropping or duplicating frames."""
    directory = out / "frames"
    directory.mkdir(parents=True, exist_ok=True)
    # Emit frame metadata and RGB pixels from the same decode. Default encoder
    # time bases can round a discontinuity to 1/24 before validation.
    rows = _ffmpeg("-copyts", "-threads", "2", "-i", source,
                   "-map", "0:v:0", "-c:v", "wrapped_avframe", "-enc_time_base:v", "demux",
                   "-fps_mode", "passthrough", "-frames:v", "97", "-f", "framecrc", "-",
                   "-map", "0:v:0", "-map_metadata", "-1", "-c:v", "png", "-pix_fmt", "rgb24",
                   "-threads", "4", "-compression_level", "2", "-fps_mode", "passthrough",
                   "-frames:v", "97", "-start_number", "0", directory / "%05d.png").splitlines()
    header = dict(row[1:].split(": ", 1) for row in rows if row.startswith("#") and ": " in row)
    pts = [int(row.split(",")[2]) for row in rows if row and not row.startswith("#")]
    if len(pts) != 96:
        raise ValueError(f"Expected 96 frames, decoded {len(pts)}")
    tick = Fraction(header["tb 0"])
    if any((p - pts[0]) * tick != Fraction(i, 24) for i, p in enumerate(pts)):
        raise ValueError("Expected continuous 24 fps source timestamps")
    width, height = map(int, header["dimensions 0"].split("x"))
    sar = Fraction(header["sar 0"]) or 1
    if abs(width / height * sar * 9 / 16 - 1) > .001:
        raise ValueError("Expected a 16:9 source")
    frames = [dict(frame_index=i, frame_number=i + 1, pts=p, time=i / 24)
              for i, p in enumerate(pts)]
    indices = _sample(frames, directory, (width, height))
    info = dict(width=width, height=height, fps=24, time_base=str(tick),
                sample_aspect_ratio=str(sar), frames=frames, indices=indices)
    write_json(out / "frames.json", info)
    return info


_COLORS = ("#00edff", "#ffd03b", "#ff82d4", "#78ff70", "#ff9360", "#b8b1ff", "#ffffff")
_INK = "#111c30"


def _index(tracks: dict) -> dict:
    by_id = {}
    for row in tracks["tracks"]:
        by_id.setdefault(row["id"], {})[row["frame_index"]] = row
    return by_id


def _contour(mask_root: Path, name: str, size: tuple[int, int]) -> Image.Image:
    path = (mask_root / name).resolve()
    if not path.is_relative_to((mask_root / "masks").resolve()):
        raise ValueError("Mask path outside source masks")
    with Image.open(path) as mask:
        if mask.size != size:
            raise ValueError("Mask and source resolution differ")
        pixels = np.asarray(mask.convert("L")) != 0
    # Mark both sides of the boundary. No outline is drawn around the frame itself.
    edge = np.zeros_like(pixels)
    horizontal = pixels[:, 1:] != pixels[:, :-1]
    vertical = pixels[1:] != pixels[:-1]
    edge[:, 1:] |= horizontal
    edge[:, :-1] |= horizontal
    edge[1:] |= vertical
    edge[:-1] |= vertical
    return Image.fromarray(edge)


def _annotate(path: Path, index: int, by_id: dict, mask_root: Path, *, tile=False) -> Image.Image:
    with Image.open(path) as frame:
        image = frame.convert("RGB")
    original = image.size
    if tile:
        image = image.resize((512, 288), Image.Resampling.LANCZOS)
    width, height = image.size
    sx, sy = width / original[0], height / original[1]
    font_size = max(9, min(width // 20, max(14, height // 36)))
    font = ImageFont.load_default(size=font_size)
    draw = ImageDraw.Draw(image)
    labels = []
    for k, (name, track) in enumerate(by_id.items()):
        row = track.get(index)
        if not row or row["status"] != "visible":
            continue
        color = _COLORS[k % len(_COLORS)]
        if row["mask_path"]:
            edge = _contour(mask_root, row["mask_path"], original)
            if tile:
                edge = edge.convert("L").resize(image.size, Image.Resampling.BOX)
                edge = edge.point(lambda p: 255 if p else 0)
            image.paste(color, mask=edge)
        if not tile:
            points = []
            for i in range(index, max(-1, index - 24), -1):
                sample = track.get(i)
                if not sample or sample["status"] != "visible" or sample["center_px"] is None:
                    break  # Never connect two detections across missing observations.
                points.append(tuple(sample["center_px"]))
            if len(points) >= 2:
                draw.line(points, _INK, width=max(3, height // 180))
                draw.line(points, color, width=max(1, height // 300))
        if row["bbox_px"]:
            left, top, right, bottom = row["bbox_px"]
            labels.append((name, color, (left + right) * sx / 2, top * sy, bottom * sy))

    # Move colliding ID labels to opposite sides during close approaches.
    title = f"Frame {index + 1}   i={index}   {index / 24:.3f} s"
    label_h = font_size + 6
    occupied = []
    for text, color, center, top, bottom in [(title, "white", 0, 0, 0), *labels]:
        length = ceil(draw.textlength(text, font=font)) + 8
        x = max(0, min(width - length, round(center - length / 2)))
        for y in (round(top) - label_h - 2, round(bottom) + 2, round(top) + 2):
            y = max(0, min(height - label_h, y))
            if all(x + length <= a or x >= b or abs(y - c) >= label_h for a, b, c in occupied):
                break
        occupied.append((x, x + length, y))
        draw.rounded_rectangle((x, y, x + length, y + label_h), radius=3, fill=_INK)
        draw.text((x + 4, y + label_h / 2), text, fill=color, font=font, anchor="lm")
    return image


def overlay(frames: list[Path], tracks: dict, mask_root: Path, output: Path) -> None:
    """Write an annotated inspection clip on the original frame grid."""
    if len(frames) != 96:
        raise ValueError("Overlay requires 96 frames")
    by_id = _index(tracks)
    with Image.open(frames[0]) as image:
        size = image.size
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / "tracks.mp4"
        writer = imageio_ffmpeg.write_frames(
            staged, size, fps=24, macro_block_size=1, codec="libx264", quality=7,
            output_params=["-threads", "2", "-movflags", "+faststart"])
        with closing(writer):
            next(writer)
            for i, path in enumerate(frames):
                writer.send(_annotate(path, i, by_id, mask_root).tobytes())
        check_clip(staged)
        staged.replace(output)


def montage(frames: list[Path], tracks: dict, mask_root: Path, indices: list[int], output: Path) -> None:
    """Provide the planner with selected source pixels and track IDs only."""
    if not indices or any(type(i) is not int or not 0 <= i < len(frames) for i in indices):
        raise ValueError("Expected indices within the source timeline")
    by_id = _index(tracks)
    columns = ceil(sqrt(len(indices)))
    sheet = Image.new("RGB", (columns * 512, ceil(len(indices) / columns) * 288), _INK)
    for j, i in enumerate(indices):
        image = _annotate(frames[i], i, by_id, mask_root, tile=True)
        sheet.paste(image, (j % columns * 512, j // columns * 288))
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output, quality=94)
