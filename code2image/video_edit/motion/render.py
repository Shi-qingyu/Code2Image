"""Rasterize pixel-space tracks. Only review images contain RGB context and labels."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ...video import video_writer


_COLORS = ("#27c9eb", "#ff9c32", "#87df52", "#f35c94", "#9688ff", "#ffe052", "#36e6b5")
_COCO = ((0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 6), (5, 6),
         (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12),
         (11, 13), (13, 15), (12, 14), (14, 16))
_SOURCE, _TARGET, _STATIC = "#55dcff", "#ff9d30", "#dce3ef"


def _pixels(coords, scale):
    # Keep off-screen extrapolations outside the canvas but within Pillow's integer range.
    return np.rint(np.clip(coords * scale, -65536, 65536)).astype(int).tolist()


def _draw(draw, obj, row, color, *, scale=1., width=2, solid=False):
    kind = obj["representation"]
    if kind in ("bbox", "center_radius"):
        if not np.isfinite(row).all():
            return
        shape = draw.rectangle
        if kind == "center_radius":
            shape = draw.ellipse
            row = np.r_[row[:2] - row[2], row[:2] + row[2]]
        shape(_pixels(row, scale), outline=color, width=width, fill=color if solid else None)
        return
    if kind not in ("skeleton", "points"):
        raise ValueError(f"Unknown representation {kind!r}")
    valid = np.isfinite(row).all(axis=1)
    xy = _pixels(np.where(valid[:, None], row, 0), scale)
    if kind == "skeleton":
        for a, b in obj.get("edges", _COCO if len(row) == 17 else ()):
            if valid[a] and valid[b]:
                draw.line(xy[a] + xy[b], fill=color, width=width)
    for i in np.flatnonzero(valid):
        x, y = xy[i]
        draw.ellipse((x - width, y - width, x + width, y + width), fill=color)


def render_frame(motion, info, frame_index, mode="layout"):
    """Return one RGB uint8 control frame with a stable color per object."""
    if mode not in ("layout", "scribble"):
        raise ValueError("Control mode must be layout or scribble")
    video = info["video"]
    canvas = Image.new("RGB", (video["width"], video["height"]))
    draw = ImageDraw.Draw(canvas)
    width = max(2, min(canvas.size) // 160)
    for i, obj in enumerate(info["objects"]):
        _draw(draw, obj, motion[obj["key"]][frame_index], _COLORS[i % len(_COLORS)],
              width=width, solid=mode == "layout")
    return np.asarray(canvas)


def render_control(motion, info, path: Path, mode="layout"):
    video = info["video"]
    if video["width"] % 2 or video["height"] % 2:
        raise ValueError("H.264 yuv420p controls require even width and height")
    with video_writer(path, video["width"], video["height"], video["fps"]) as write:
        for index in range(video["num_frames"]):
            write(render_frame(motion, info, index, mode))


def _trail(draw, rows, color, scale):
    if rows.ndim == 3:
        count = np.isfinite(rows).all(axis=-1).sum(axis=1)
        xy = np.nansum(rows, axis=1) / np.maximum(1, count[:, None])
        xy[count == 0] = np.nan
    elif rows.shape[1] == 4:
        xy = (rows[:, :2] + rows[:, 2:]) / 2
    else:
        xy = rows[:, :2]
    valid = np.isfinite(xy).all(axis=1)
    for i in np.flatnonzero(valid[:-1] & valid[1:]):
        draw.line(_pixels(xy[i:i + 2].reshape(-1), scale), fill=color, width=2)


def render_preview(source, target, info, path: Path, *, frames=None, indices=None):
    """Overlay source and edited shapes with half-second trails on sampled source frames."""
    video = info["video"]
    n, w, h = video["num_frames"], video["width"], video["height"]
    if indices is None:
        indices = np.linspace(0, n - 1, min(n, 8), dtype=int)
    if not len(indices) or any(i < 0 or i >= n for i in indices):
        raise ValueError("Expected at least one valid preview frame")
    scale = min(400 / w, 300 / h)
    size = max(1, round(w * scale)), max(1, round(h * scale))
    columns = min(len(indices), 4 if w >= h else 6)
    rows = (len(indices) + columns - 1) // columns
    sheet = Image.new("RGB", (max(320, size[0] * columns), 30 + size[1] * rows), "#0d1524")
    font = ImageFont.load_default(size=15)
    header = ImageDraw.Draw(sheet)
    for x, label, color in ((10, "Source", _SOURCE), (102, "Target", _TARGET),
                            (192, "Unchanged", _STATIC)):
        header.text((x, 6), label, fill=color, font=font)
    edited = {key for key in source if not np.array_equal(source[key], target[key], equal_nan=True)}
    trail = max(1, round(video["fps"] / 2))
    for cell, i in enumerate(indices):
        panel = Image.new("RGB", size, "#111824")
        if frames is not None:
            with Image.open(frames[i]) as rgb:
                panel = Image.blend(panel, rgb.convert("RGB").resize(size, Image.Resampling.LANCZOS), .58)
        draw = ImageDraw.Draw(panel)
        for obj in info["objects"]:
            key = obj["key"]
            if key not in edited:
                _draw(draw, obj, source[key][i], _STATIC, scale=scale, width=1)
        for motion, color in ((source, _SOURCE), (target, _TARGET)):
            for obj in info["objects"]:
                key = obj["key"]
                if key in edited:
                    track = motion[key]
                    _trail(draw, track[max(0, i - trail):i + 1], color, scale)
                    _draw(draw, obj, track[i], color, scale=scale)
        draw.text((6, 4), f"#{i}", fill="white", font=font, stroke_width=2, stroke_fill="black")
        sheet.paste(panel, (cell % columns * size[0], 30 + cell // columns * size[1]))
    sheet.save(path, format="PNG")
