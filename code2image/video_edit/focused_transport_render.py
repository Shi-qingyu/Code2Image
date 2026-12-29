"""Composite a simulated payload with the observed exit and fixed conveyor."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from ..runtime import write_json
from ..video import video_writer
from .focused_transport import simulate


def _mask(source, name, frame):
    with Image.open(source / "masks" / name / f"{frame:05d}.png") as im:
        return im.convert("L")


def _cutout(source, name, frame):
    mask = _mask(source, name, frame)
    box = mask.getbbox()
    if not box:
        raise ValueError("No visible payload in the selected frame")
    with Image.open(source / "frames" / f"{frame:05d}.png") as im:
        sprite = im.convert("RGB").crop(box)
    alpha = mask.crop(box).filter(ImageFilter.MinFilter(3)).filter(ImageFilter.GaussianBlur(0.8))
    sprite.putalpha(alpha)
    return sprite


def _exit(source, options, anchor, plate, size, right):
    """Use the closed silhouette for the opening. Its interior was never observed."""
    mask = _mask(source, options["barrier_id"], anchor)
    left, top, end, bottom = mask.getbbox()
    scale = np.array(size) / mask.size
    clean = plate.original(anchor)
    # SAM can merge fixed jambs with the hanging panel. Keep bright side
    # fittings when the panel is dark, and clip the payload at the near jamb.
    with Image.open(source / "frames" / f"{anchor:05d}.png") as frame:
        gray = np.asarray(frame.convert("L").crop((left, top, end, bottom)))
    panel = np.array(mask.crop((left, top, end, bottom)))
    mid = np.median(gray[panel > 0])
    side = np.linspace(0, 1, end - left)
    if mid < 65:
        fittings = (gray > max(mid + 8, 1.35 * mid)) & (np.abs(side - 0.5) > 0.23)
        panel[fittings] = 0
        mask.paste(Image.fromarray(panel), (left, top))
        interior = np.flatnonzero((panel > 0).mean(0) > 0.4)
        if len(interior) >= 0.5 * len(side):
            end = left + interior[-1] + 1
            left += interior[0]
    gate = mask.resize(size, Image.Resampling.LANCZOS)
    # Retain the trim and the visible deck. Approximate the unobserved tunnel
    # with a falloff from the darkest part of the hanging panel.
    shade = np.percentile(clean[np.asarray(gate) > 128], 10, axis=0)
    y, x = np.ogrid[: size[1], : size[0]]
    depth = ((x / scale[0] - left) if right else (end - x / scale[0])) / (end - left)
    falloff = np.clip((y / scale[1] - top) / (bottom - top), 0, 1)
    intensity = 0.25 + 0.65 * falloff + 0.1 * depth.clip(0, 1)
    opening = Image.fromarray(np.uint8(shade * intensity[..., None]))
    # Only restore the observed empty machine and deck in the path of the
    # original action. This also removes cast shadows outside the SAM mask.
    region = np.asarray(_mask(source, options["barrier_id"], anchor).resize(size)) > 0
    for key in ("belt_id", "support_id"):
        path = source / "masks" / options[key] / f"{anchor:05d}.png"
        if path.is_file():
            region |= np.asarray(_mask(source, options[key], anchor).resize(size)) > 0
    region = Image.fromarray(region).convert("L").filter(ImageFilter.MaxFilter(7))
    background = Image.fromarray(clean)
    background.paste(opening, (0, 0), gate)
    # The payload is hidden behind the near jamb before it emerges.
    visible = (depth >= 0) & ((depth >= 1) | (y >= top * scale[1]))
    light = np.clip(0.35 + depth, 0.35, 1.0)
    return background, region, visible, light, scale


def _draw(rgb, sprite, pose, exit_data):
    background, region, visible, light, scale = exit_data
    canvas = Image.fromarray(rgb)
    canvas.paste(background, mask=region)
    center = np.asarray(pose["center_px"]) * scale
    w, h = np.maximum(1, np.rint(np.asarray(pose["size_px"]) * scale)).astype(int)
    body = sprite.resize((w, h), Image.Resampling.LANCZOS).rotate(
        -pose["angle_deg"], resample=Image.Resampling.BICUBIC, expand=True
    )
    x, y = np.rint(center - np.asarray(body.size) / 2).astype(int)
    layer = Image.new("RGBA", canvas.size)
    layer.paste(body, (x, y))
    color = np.asarray(layer)
    alpha = color[:, :, 3] * visible
    shadow = Image.new("L", canvas.size)
    footprint = (
        sprite.getchannel("A")
        .resize((w, max(1, h // 3)))
        .rotate(-pose["angle_deg"], resample=Image.Resampling.BICUBIC, expand=True)
    )
    angle = np.radians(pose["angle_deg"])
    contact_center = center + 0.45 * h * np.array([-np.sin(angle), np.cos(angle)])
    shadow.paste(footprint, tuple(np.rint(contact_center - np.array(footprint.size) / 2).astype(int)))
    contact = np.asarray(shadow.filter(ImageFilter.GaussianBlur(0.07 * h)))
    base = np.asarray(canvas) * (1 - 0.6 * visible * contact / 255)[..., None]
    a = (alpha / 255)[..., None]
    return np.uint8(base * (1 - a) + color[:, :, :3] * light[..., None] * a)


def run(job, plate, out):
    source = Path(job["source"])
    options = dict(job["transport"])
    key = options.pop("keyframe")
    anchor = options.pop("anchor_frame")
    poses, metrics = simulate(source, calibration=job["transport_calibration"], **options)
    if len(poses) != len(plate) or not all(
        np.isfinite([*p["center_px"], *p["size_px"], p["angle_deg"]]).all() and min(p["size_px"]) > 0
        for p in poses
    ):
        raise ValueError("Invalid transport projection")
    scene = job["scene"]
    size = scene["width"], scene["height"]
    sprite = _cutout(source, options["body_id"], key)
    right = metrics["seam_px"][0] > metrics["entry_px"][0]
    exit_data = _exit(source, options, anchor, plate, size, right)
    with video_writer(out / "draft.mp4", *size, scene["fps"]) as emit:
        for i, pose in enumerate(poses):
            if i < job["start"]:
                emit(plate.original(i))
            else:
                emit(_draw(plate.frame(i), sprite, pose, exit_data))
    write_json(out / "transport.json", {"poses": poses, "solver": metrics})
    return dict(
        metrics,
        appearance_frame=key,
        opening_frame=anchor,
        reference_check={"skipped": "simulating the exit without the barrier"},
    )
