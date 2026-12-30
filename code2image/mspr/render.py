"""Optional CPU rendering of posed Gaussian assets on a fixed-camera source plate."""

from collections.abc import Iterable
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from ..focused_plate import FocusedPlate, _CLEAR, _ERASE, _RING, _UNRELIABLE
from ..splat import _project
from ..video import video_writer


def _compose(rgb, pixel, alpha, color, splat):
    # Near to far within each pixel. Prefix sums of log transmittance avoid
    # a per-pixel Python loop and underflow over long stacks of occluders.
    order = np.argsort(pixel, kind="stable")
    p = pixel[order]
    start = np.r_[0, np.flatnonzero(p[1:] != p[:-1]) + 1]
    a = alpha[order].astype(float)
    # Clip unit opacity only inside log1p so opaque pixels never cause inf - inf.
    log = np.empty(len(p) + 1)
    log[0] = 0.
    np.cumsum(np.log1p(-np.minimum(a, 1 - 1e-15)), out=log[1:])
    rel = log[:-1] - np.repeat(log[start], np.diff(np.r_[start, len(p)]))
    weight = a * np.exp(rel)
    add = np.add.reduceat(color[splat[order]] * weight[:, None], start, axis=0)
    trans = np.exp(np.diff(np.r_[log[start], log[-1]]))
    rgb[p[start]] = add + trans[:, None] * rgb[p[start]]


def _rasterize(means, covariances, colors, opacities, view, K, background, *, chunk=65536):
    """Match the CPU rasterizer's footprint, depth order and pixel filter."""
    ids, uv, cov = _project(
        np.asarray(means, float), np.asarray(covariances, float), np.asarray(view), np.asarray(K)
    )
    xx, xy, yy = cov[:, 0, 0], cov[:, 0, 1], cov[:, 1, 1]
    area = np.maximum(xx*yy - xy**2, 0.)
    xx, yy = xx + 1/12, yy + 1/12
    det = xx*yy - xy**2
    peaks = (np.ravel(opacities)[ids] * np.sqrt(area / det)).astype('f')
    a, b, c = (t.astype('f') for t in (1/xx, xy/xx, xx/det))
    h, w = background.shape[:2]
    radius = 3.5 * np.sqrt(np.column_stack((xx, yy)))
    lo = np.ceil(uv - radius).clip(0, (w,h)).astype(np.int32)
    hi = (np.floor(uv + radius) + 1).clip(0, (w,h)).astype(np.int32)
    nx, ny = (hi - lo).T
    counts = np.where(peaks > 0, nx * ny, 0)
    # Prefix offsets into the flattened per-splat rectangles. Only materialize
    # one block of pixel contributions, even for very large projected splats.
    offsets = np.r_[0, np.cumsum(counts)]
    palette = np.asarray(colors, 'f')[ids] * 255
    uv = uv.astype('f')
    rgb = background.astype('f').reshape(-1, 3)
    # Process far-to-near batches. A single splat can cross a batch boundary.
    for first in range(0, offsets[-1], chunk):
        last = min(first + chunk, offsets[-1])
        begin = np.searchsorted(offsets, first, side='right') - 1
        end = np.searchsorted(offsets, last)
        size = counts[begin:end].copy()
        size[0] -= first - offsets[begin]
        size[-1] -= offsets[end] - last
        i = np.repeat(np.arange(begin, end, dtype=np.int32), size)
        row, col = np.divmod((np.arange(first, last) - offsets[i]).astype(np.int32), nx[i])
        x, y = lo[i, 0] + col, lo[i, 1] + row
        dx = x.astype('f') - uv[i, 0]
        dy = y.astype('f') - uv[i, 1]
        d2 = a[i] * dx**2 + c[i] * (dy - b[i]*dx)**2
        alpha = peaks[i] * np.exp(-.5*d2)
        _compose(rgb, (y*w+x)[::-1], alpha[::-1], palette, i[::-1])
    return np.rint(rgb).clip(0, 255).astype(np.uint8).reshape(background.shape)


class _TimedPlate(FocusedPlate):
    """Decode and restore once, keeping only one extra group of masks in memory."""

    def __init__(self, source, names, width, height, removals):
        self.removals = removals
        super().__init__(source, names, width, height)

    def _masks(self, source, names, pool, anchored):
        groups = {}
        for name in names:
            groups.setdefault(self.removals.get(name, 0), []).append(name)
        merged = None
        for start, group in sorted(groups.items()):
            layer = super()._masks(source, group, pool, anchored)
            if merged is None:
                merged = layer
                # Before deletion neither erase the object nor borrow its pixels
                # to fill holes later. Include the plate's edge and shadow margin.
                prefix = merged[:start]
                prefix[prefix != _CLEAR] = _UNRELIABLE
                continue
            for i, (dst, src) in enumerate(zip(merged, layer, strict=True)):
                if i < start:
                    dst[(src != _CLEAR) & ((dst != _ERASE) | (src == _ERASE))] = _UNRELIABLE
                else:
                    dst[(src == _RING) & (dst == _CLEAR)] = _RING
                    dst[(src == _UNRELIABLE) & (dst != _ERASE)] = _UNRELIABLE
                    dst[src == _ERASE] = _ERASE
            del layer, src
        return merged


def render(source: Path, out: Path, scene: dict, remove_ids: list[str],
           frames: Iterable[list[dict]], *, starts=None, removals=None) -> dict:
    """Stream world-space Gaussians and publish only a full-length silent draft."""
    width, height = scene["width"], scene["height"]
    if width % 2 or height % 2:
        raise ValueError("H.264 yuv420p requires even width and height")
    removals = {} if removals is None else dict(removals)
    if removals.keys() - set(remove_ids) or any(
        type(i) is not int or not 0 <= i < scene["frames"] for i in removals.values()
    ):
        raise ValueError("Removals require tracked source IDs and zero-based frames in the clip")
    plate = _TimedPlate(source, remove_ids, width, height, removals)
    if len(plate) != scene["frames"]:
        raise ValueError("Source and scene frame counts differ")
    starts = starts or {}
    observed_until = {name: removals.get(name, starts.get(name, 0)) for name in remove_ids}
    peak = drawn = 0
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as tmp:
        path = Path(tmp) / "draft.mp4"
        with video_writer(path, width, height, scene["fps"]) as write:
            for i, assets in zip(range(len(plate)), frames, strict=True):
                rgb = background = plate.frame(i)
                if assets:
                    # Sort by depth once across all objects, including clones.
                    fields = ("means", "covariances", "colors")
                    arrays = [np.concatenate([a[k] for a in assets]) for k in fields]
                    opacity = np.concatenate([np.ravel(a["opacities"]) for a in assets])
                    rgb = _rasterize(*arrays, opacity, scene["view"], scene["K"], rgb)
                    peak = max(peak, len(opacity))
                    drawn += 1
                # Preserve the visible foreground until attachment or deletion,
                # even when an unrelated splat projects onto the same pixels.
                original = None
                for name, end in observed_until.items():
                    if i >= end or (name in removals and not assets):
                        continue
                    mask_path = source / "masks" / name / f"{i:05d}.png"
                    if mask_path.is_file():
                        with Image.open(mask_path) as image:
                            mask = np.asarray(image.convert("L").resize((width, height))) > 127
                        if name in removals:
                            rgb[mask] = background[mask]
                        else:
                            if original is None:
                                original = plate.original(i)
                            rgb[mask] = original[mask]
                write(rgb)
        path.replace(out / "draft.mp4")
    return {"plate": plate.metrics, "frames_with_assets": drawn, "peak_splats": peak,
            "removed_from_frame": removals}
