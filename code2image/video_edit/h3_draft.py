"""Shared contract for the PhyCoVE driver and the isolated SGLang worker."""

from math import isclose

SGLANG_VERSION = "1.0.0"
PIPELINE = "Code2VideoDraftH3Pipeline"


def pad_frames(frames, count):
    """Keep the 24 fps time axis intact when H3 rounds up to 17n + 5 frames."""
    import numpy as np

    if frames.ndim != 4 or frames.shape[-1] != 3 or not 0 < len(frames) <= count:
        raise ValueError(f"Invalid draft shape {frames.shape} for {count} target frames")
    if len(frames) == count:
        return frames
    padded = np.empty((count, *frames.shape[1:]), dtype=frames.dtype)
    padded[:len(frames)] = frames
    padded[len(frames):] = frames[-1]
    return padded


def initialize(state, sigmas, draft_rows, strength, *, schedule="nearest"):
    """Mix packed target rows with the native seeded noise, before H3 adds references."""
    if not 0 < strength < 1:
        raise ValueError("Expected draft noise strength in (0, 1)")
    if schedule not in ("nearest", "exact"):
        raise ValueError("Expected nearest or exact draft schedule")
    video, audio = sigmas["video"], sigmas["audio"]
    if len(video) != len(audio) or len(video) < 3:
        raise ValueError("Expected matching audio/video schedules with an interior step")
    for grid in (video, audio):
        if grid[0] != 1 or grid[-1] != 0 or not all(a > b for a, b in zip(grid, grid[1:])):
            raise ValueError("Expected a strictly decreasing H3 schedule from 1 to 0")
    v_noise, a_noise = state["initial_video_rows"], state["initial_audio_rows"]
    if v_noise.ndim != 2 or a_noise.ndim != 2 or draft_rows.shape != v_noise.shape:
        raise ValueError(f"Invalid draft/target shapes {draft_rows.shape}, {v_noise.shape}, {a_noise.shape}")
    k = min(range(1, len(video) - 1), key=lambda i: abs(video[i] - strength))
    if schedule == "exact":
        # Keep all subsequent native steps. Avoid adding a near-zero interval
        # when H3's float32 grid represents the requested decimal inexactly.
        if isclose(video[k], strength, rel_tol=1e-7):
            audio_start = audio[k]
        else:
            if video[k] < strength:
                k -= 1
            # Interpolate along the paired grid, as audio has its own shift.
            fraction = (strength - video[k + 1]) / (video[k] - video[k + 1])
            audio_start = audio[k + 1] + fraction * (audio[k] - audio[k + 1])
        video = [strength, *video[k + 1:]]
        audio = [audio_start, *audio[k + 1:]]
    else:
        video, audio = video[k:], audio[k:]
    # The joint DiT still requires audio rows. Use a zero normalized latent
    # prior for this silent experiment and skip audio VAE decoding.
    updated = dict(state, initial_video_rows=(1 - video[0]) * draft_rows + video[0] * v_noise,
                   initial_audio_rows=audio[0] * a_noise)
    remaining = dict(sigmas, video=video, audio=audio)
    return updated, remaining, k
