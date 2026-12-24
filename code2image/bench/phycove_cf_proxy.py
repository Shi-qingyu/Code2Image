"""Local CF_proxy for aligned PhyCoVE clips.

This borrows the signed change projection in data/PhyCoVE/README.md. Official
CF uses object tracks checked by humans, as described in PhyCoVE's
eval/metrics/README.md. Grid measurements here cannot identify objects or
verify their presence. Camera drift, exposure changes and differences between
real takes can affect the proxy. Its values are unsuitable for comparison
with the paper's results.
"""

import numpy as np


# Minimum source-to-target contrast in 8-bit intensity levels. These local
# heuristics suppress small codec differences in the pooled measurements.
_THRESHOLDS = {"rgb": 8.0, "foreground": 6.0, "motion": 6.0}


def _features(video: np.ndarray, onset: int) -> dict[str, np.ndarray]:
    """Pool into at most 32 x 18 cells, including partial cells at the edges."""
    frames, height, width, _ = video.shape
    y = np.linspace(0, height, min(height, 18) + 1, dtype=np.intp)
    x = np.linspace(0, width, min(width, 32) + 1, dtype=np.intp)
    area = (np.diff(y)[:, None] * np.diff(x)).astype(np.float32)

    def pool(frame):
        rows = np.add.reduceat(frame, y[:-1], axis=0, dtype=np.float32)
        return np.add.reduceat(rows, x[:-1], axis=1) / area[..., None]

    rgb = np.empty((frames, *area.shape, 3), dtype=np.float32)
    motion = np.zeros(rgb.shape[:-1], dtype=np.float32)
    foreground = np.empty_like(motion)
    for i, frame in enumerate(video):
        rgb[i] = pool(frame)
        if i > 0 and i != onset:
            # Take absolute differences before pooling to retain movement
            # within a cell. Only one full-resolution float frame is needed.
            diff = np.subtract(frame, video[i - 1], dtype=np.float32)
            motion[i] = pool(np.abs(diff, out=diff)).mean(axis=-1)

    # Separate backgrounds keep the future edit out of the history. A static
    # insertion or removal still contributes through signed RGB differences.
    for segment in (slice(0, onset), slice(onset, frames)):
        grid = rgb[segment]
        if len(grid):
            background = np.median(grid, axis=0)
            foreground[segment] = np.abs(grid - background).mean(axis=-1)
    return {"rgb": rgb, "foreground": foreground, "motion": motion}


def _component(source, target, candidate, onset, threshold):
    expected = target - source
    observed = candidate - source
    change = expected[onset:]
    active = np.abs(change) >= threshold
    active_frames = int(active.reshape(len(active), -1).any(axis=1).sum())
    details = {"threshold": threshold, "active_frames": active_frames}
    # Ignore isolated flashes, but allow interventions in the last two frames.
    if active_frames < min(3, len(change)):
        return {**details, "score": None, "reason": "insufficient_reference_change"}

    desired = change[active]
    actual = observed[onset:][active]
    projection = float((actual * desired).sum(dtype=np.float64)
                       / (desired * desired).sum(dtype=np.float64))
    # Same soft overshoot rule as PhyCoVE eval/metrics/common/region_lib.py.
    adjusted = max(0.0, 2.0 - projection) if projection > 1 else projection
    penalty = 0.0
    if onset:
        # Measure early departures in cells affected by the edit, allowing
        # both codec noise and the observed disagreement between references.
        affected = active.any(axis=0)
        allowance = np.maximum(np.abs(expected[:onset]), threshold)
        excess = np.maximum(np.abs(observed[:onset]) - allowance, 0)
        penalty = float(excess[:, affected].sum(dtype=np.float64)
                        / np.abs(desired).sum(dtype=np.float64))
    return {
        **details,
        "projection": projection,
        "history_penalty": penalty,
        "score": float(np.clip(adjusted - penalty, -1, 1)),
    }


def score(source: np.ndarray, target: np.ndarray, candidate: np.ndarray, onset: int) -> dict:
    """Return CF_proxy in [-1, 1] or None when no reference change qualifies.

    Inputs are aligned uint8 RGB clips of 96 frames at 24 fps. The first frame
    affected by the intervention is zero-based. Each usable component gets
    equal weight. A source copy scores 0 and a target copy scores 1.
    """
    if not isinstance(onset, (int, np.integer)) or not 0 <= onset < 96:
        raise ValueError("onset must be a zero-based frame index in [0, 95]")
    onset = int(onset)
    for video in (source, target, candidate):
        if (video.dtype != np.uint8 or video.ndim != 4 or video.shape[0] != 96
                or video.shape[-1] != 3 or min(video.shape[1:3]) < 1
                or video.shape != source.shape):
            raise ValueError("Expected matching uint8 RGB videos of shape [96, H, W, 3]")

    src, tgt, pred = (_features(video, onset) for video in (source, target, candidate))
    components = {
        name: _component(src[name], tgt[name], pred[name], onset, threshold)
        for name, threshold in _THRESHOLDS.items()
    }
    values = [item["score"] for item in components.values() if item["score"] is not None]
    return {
        "cf_proxy": sum(values) / len(values) if values else None,
        "available": bool(values),
        "reason": None if values else "insufficient_reference_change",
        "onset": onset,
        "components": components,
    }
