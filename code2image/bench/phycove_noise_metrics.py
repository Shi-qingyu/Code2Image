"""Local appearance and motion diagnostics for the H3 draft-noise sweep."""

from pathlib import Path
import subprocess

import imageio_ffmpeg
import numpy as np


def _read(path: Path) -> np.ndarray:
    """Area-resize the first 96 aligned frames, excluding H3's extra tail."""
    result = subprocess.run([
        imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-v", "error", "-xerror",
        "-threads", "2", "-i", str(path), "-map", "0:v:0", "-an", "-filter_threads", "1",
        "-vf", "scale=256:144:flags=area,setsar=1", "-frames:v", "96", "-threads", "1",
        "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1",
    ], capture_output=True, timeout=120)
    if result.returncode:
        raise ValueError(f"FFmpeg failed for {path}: {result.stderr.decode(errors='replace')[-500:]}")
    if len(result.stdout) != 96 * 144 * 256 * 3:
        raise ValueError(f"Expected at least 96 frames in {path}")
    return np.frombuffer(result.stdout, np.uint8).reshape(96, 144, 256, 3)


def _delta(a, b):
    """Per-pixel sum of absolute RGB differences, in [0, 765]."""
    diff = np.subtract(a, b, dtype=np.int16)
    return np.abs(diff, out=diff).sum(axis=-1, dtype=np.int16)


def _activity(clip):
    # Work in channel sums throughout. The factor of three cancels in IoU.
    return np.maximum(_delta(clip[4:], clip[:-4]) - 3 * 10, 0)


def _metrics(source, target, draft, output):
    keep = _delta(source, target) <= 3 * 5
    conflict = keep & (_delta(source, draft) >= 3 * 25)
    error = _delta(source, output)

    def mae(mask):
        return float(error[mask].mean() / 3) if mask.any() else None

    a, b = _activity(draft), _activity(output)
    union = np.maximum(a, b).sum(dtype=np.int64)
    return dict(source_mae=mae(keep), source_coverage=float(keep.mean()),
                conflict_source_mae=mae(conflict),
                draft_motion=float(np.minimum(a, b).sum(dtype=np.int64) / union) if union else None)


def measure(source: Path, target: Path, draft: Path, output: Path) -> dict[str, float | None]:
    """Measure the first 96 frames at 256×144, assuming aligned 24 fps inputs.

    source_mae is output vs. source RGB MAE (0–255) on pixels where target
    differs from source by at most 5 on average across channels. source_coverage
    is their fraction. conflict_source_mae restricts this to pixels where the
    draft differs from source by at least 25. Empty masks return None for MAE.

    draft_motion is the soft IoU of draft and output activity over space and
    time. Activity is mean absolute RGB change over four frames above a noise
    floor of 10. If neither clip is active, IoU is None. This compares the
    location and strength of changes. It cannot track identities or directions.
    """
    return _metrics(*(_read(path) for path in (source, target, draft, output)))
