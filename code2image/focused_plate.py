"""Remove selected tracks while keeping the rest of a fixed-camera video in motion."""

import json
import re
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

_CLEAR, _ERASE, _UNRELIABLE, _RING = 0, 1, 2, 3


def _edges(mask):
    erased = mask == _ERASE
    if not erased.any():
        return
    if (mask == _UNRELIABLE).any():
        # A weakly tracked object can leave an island inside a second
        # object being removed. Only fill when enclosed on both axes.
        island = mask == _UNRELIABLE
        for axis in (0, 1):
            island &= np.logical_or.accumulate(erased, axis=axis)
            reverse = np.logical_or.accumulate(np.flip(erased, axis), axis=axis)
            island &= np.flip(reverse, axis)
        mask[island] = _ERASE
    h, w = erased.shape
    step = round(min(h, w) / 50)
    if step < 2:
        return
    # Search a narrow band for cast shadows. An expanded mask alone
    # would also cut into nearby moving subjects.
    small = Image.fromarray(erased.astype(np.uint8) * 255).resize(
        (w // step, h // step), Image.Resampling.BOX
    )
    near = small.filter(ImageFilter.MaxFilter(5)).resize(
        (w, h), Image.Resampling.NEAREST
    )
    mask[(mask == _CLEAR) & (np.asarray(near) != 0)] = _RING


def _shadow(current, donor):
    """Require darkening with approximately unchanged chromaticity."""
    current = current.astype(np.float32)
    donor = donor.astype(np.float32)
    scale = current.sum(1) / np.maximum(donor.sum(1), 1)
    error = np.abs(current - donor * scale[:, None]).max(1)
    return (scale > 0.18) & (scale < 0.94) & (error < 11)


def _inpaint(rgb, holes):
    """Fill never-exposed pixels by propagating observed colors up a pyramid and back."""
    if holes.all():
        raise ValueError("No observed background pixels for inpainting")
    height, width = holes.shape
    # Pool over 2x2 blocks. Padded pixels and hidden foreground carry no weight.
    h, w = (height + 1) // 2, (width + 1) // 2
    valid = np.zeros((2 * h, 2 * w), dtype=bool)
    valid[:height, :width] = ~holes
    colors = np.zeros((*valid.shape, 3), dtype=np.uint8)
    colors[:height, :width] = rgb
    colors[~valid] = 0
    count = valid.reshape(h, 2, w, 2).sum((1, 3), dtype=np.uint16)
    pooled = colors.reshape(h, 2, w, 2, 3).sum((1, 3), dtype=np.uint16)
    scale = np.maximum(count, 1)[..., None]
    small = ((pooled + scale // 2) // scale).astype(np.uint8)
    if (count == 0).any():
        _inpaint(small, count == 0)
    fill = Image.fromarray(small).resize((2 * w, 2 * h), Image.Resampling.BILINEAR)
    rgb[holes] = np.asarray(fill)[:height, :width][holes]


def _restore(rgb, masks):
    """Copy the nearest clear observation at each erased pixel, preferring past ties."""
    n, height, _ = masks.shape
    time = np.arange(n, dtype=np.int32)[:, None, None]
    # Where the subject never moves far away, use the original margin
    # instead of replacing its neighborhood with invented content.
    no_distant = (masks != _CLEAR).all(axis=0)
    for mask in masks:
        mask[no_distant & (mask == _RING)] = _CLEAR
    never = (masks != _CLEAR).all(axis=0)
    temporal = spatial = 0
    # Strip processing bounds temporary index arrays even with large moving masks.
    for y in range(0, height, 16):
        part = masks[:, y : y + 16]
        target = ((part == _ERASE) | (part == _RING)) & ~never[y : y + 16]
        if not target.any():
            continue
        prev = np.where(part == _CLEAR, time, -n)
        nxt = np.where(part == _CLEAR, time, 2 * n)
        np.maximum.accumulate(prev, axis=0, out=prev)
        np.minimum.accumulate(nxt[::-1], axis=0, out=nxt[::-1])
        frames, row, col = np.nonzero(target)
        a, b = prev[target], nxt[target]
        donors = np.where(frames - a <= b - frames, a, b)
        fill = rgb[donors, y + row, col]
        ring = part[target] == _RING
        replace = ~ring
        if ring.any():
            current = rgb[frames[ring], y + row[ring], col[ring]]
            replace[ring] = _shadow(current, fill[ring])
        rgb[frames[replace], y + row[replace], col[replace]] = fill[replace]
        temporal += int(replace.sum())
    if never.any():
        for frame, mask in zip(rgb, masks, strict=True):
            holes = never & (mask == _ERASE)
            if holes.any():
                _inpaint(frame, holes)
                spatial += int(holes.sum())
    return temporal, spatial


class FocusedPlate:
    """Source-only RGB background for a set of tracked source object IDs.

    The camera must be stationary. Visible masks, a small edge margin and
    nearby shadows are replaced. Occluded or uncertain tracks never supply
    background samples within their known paths. Frames without a mask retain
    their original RGB.
    """

    def __init__(
        self, source: Path, remove_ids: Iterable[str], width: int, height: int, *, anchored=()
    ):
        if any(type(x) is not int or x <= 0 for x in (width, height)):
            raise ValueError("Plate width and height must be positive integers")
        if isinstance(remove_ids, str):
            raise TypeError("remove_ids must be a collection of source IDs")
        names = sorted(set(remove_ids))
        for name in names:
            if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,47}", name) or "__" in name:
                raise ValueError(f"Invalid source object ID {name!r}")
        source = Path(source)
        paths = sorted((source / "frames").glob("*.png"))
        if not paths or any(p.name != f"{i:05d}.png" for i, p in enumerate(paths)):
            raise ValueError(
                f"Expected consecutive PNG frames starting at 00000 in {source}"
            )
        self.frame_count = len(paths)
        self._paths = paths
        with Image.open(paths[0]) as image:
            self._original_size = image.size
        self._size = (width, height)
        self._rgb = np.empty((len(paths), height, width, 3), dtype=np.uint8)
        # Decode independently so remote frame reads can overlap.
        with ThreadPoolExecutor(max_workers=6) as pool:
            for i, rgb in enumerate(pool.map(self.original, range(len(paths)))):
                self._rgb[i] = rgb
            if names:
                masks = self._masks(source, names, pool, set(anchored))
        temporal = spatial = 0
        if names:
            temporal, spatial = _restore(self._rgb, masks)
        self.metrics = {
            "frame_count": len(paths),
            "removed_ids": names,
            "removed_pixels": temporal + spatial,
            "temporal_pixels": temporal,
            "inpaint_pixels": spatial,
        }

    def _masks(self, source, names, pool, anchored):
        n, height, width = self._rgb.shape[:3]
        masks = np.zeros((n, height, width), dtype=np.uint8)
        metadata = source / "tracks.json"
        statuses = None
        if metadata.is_file():
            rows = json.loads(metadata.read_text())["tracks"]
            statuses = {(r["id"], r["frame_index"]): r["status"] for r in rows}
        # Grow the mask to include compressed edges, antialiasing and small shadows.
        margin = round(min(height, width) / 72)

        def read_mask(path):
            with Image.open(path) as image:
                if image.size != self._original_size:
                    raise ValueError(f"Mask does not match source frame size at {path}")
                mask = image.convert("L").resize(self._size, Image.Resampling.BILINEAR)
                # Limit the morphology pass to the visible object and its margin.
                if radius and (bounds := mask.getbbox()):
                    x, y, right, bottom = bounds
                    box = (
                        max(0, x - radius),
                        max(0, y - radius),
                        min(width, right + radius),
                        min(height, bottom + radius),
                    )
                    grown = mask.crop(box).filter(ImageFilter.MaxFilter(2 * radius + 1))
                    mask.paste(grown, box)
                return np.asarray(mask) > 0

        for name in names:
            # Keep fixed borders around portals intact. Mixed observations may
            # supply erasure pixels, but never seed an appearance or a pose.
            radius = 0 if name in anchored else margin
            extra = source / "erase" / name
            has_extra = extra.is_dir()
            footprint = np.zeros((height, width), dtype=bool)
            uncertain = []
            visible = {}
            for i in range(n):
                path = source / "masks" / name / f"{i:05d}.png"
                if has_extra and (extra / path.name).is_file():
                    masks[i][read_mask(extra / path.name)] = _ERASE
                if statuses is None:
                    if not path.is_file():
                        continue
                else:
                    status = statuses.get((name, i))
                    if status in ("unknown", "occluded"):
                        uncertain.append(i)
                        continue
                    if status == "out_of_view":
                        continue
                    if status != "visible":
                        raise ValueError(
                            f"Missing or invalid track status for {name} at frame {i}"
                        )
                visible[i] = path
            for i, pixels in zip(
                visible, pool.map(read_mask, visible.values()), strict=True
            ):
                footprint |= pixels
                masks[i][pixels] = _ERASE
            if not footprint.any():
                raise ValueError(f"No visible source mask for {name}")
            for i in uncertain:
                masks[i][footprint & (masks[i] == _CLEAR)] = _UNRELIABLE
        for mask in masks:
            _edges(mask)
        return masks

    def __len__(self):
        return self.frame_count

    def original(self, i: int) -> np.ndarray:
        """Decode an unmodified source frame for the prefix before a timed edit."""
        if not 0 <= i < self.frame_count:
            raise IndexError(f"Source frame {i} outside [0, {self.frame_count})")
        path = self._paths[i]
        with Image.open(path) as image:
            if image.size != self._original_size:
                raise ValueError(f"Source frame size changed at {path}")
            return np.array(
                image.convert("RGB").resize(self._size, Image.Resampling.BILINEAR)
            )

    def frame(self, i: int) -> np.ndarray:
        """Return an independently writable H×W×3 uint8 RGB plate."""
        if not 0 <= i < self.frame_count:
            raise IndexError(f"Source frame {i} outside [0, {self.frame_count})")
        return self._rgb[i].copy()
