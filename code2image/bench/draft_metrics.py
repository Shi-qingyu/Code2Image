"""Color-tracked position accuracy for saturated red and blue tabletop objects.

Shifts in hue, shadows, occlusion or similarly colored distractors can alter
detections. This proxy cannot separate appearance failures from motion errors.
"""

from pathlib import Path

import numpy as np

from . import ball_pair_audit, draft_world


def measure(world: dict, video: Path) -> dict:
    """Score each visible tracked object, with missing detections worth zero.

    A detected center at distance d scores exp(-0.5 * (d / r)**2), where r is
    the projected world radius. Errors use world pixels and detected samples only.
    Edge frames count timestamps where any expected color touches the image border.
    The returned frame count and fps describe the untrimmed input.
    """
    colors = world.get("tracked", {"ball": "red", "blue": "blue"})
    bodies = [o for o in world["objects"] if o["id"] in colors]
    if not bodies or ("tracked" in world and len(bodies) != len(colors)):
        raise ValueError("Expected red/blue tabletop objects")
    fps, tracks = ball_pair_audit._read(video)
    # Nearest frame in absolute time. Hold the final sample only to its end time.
    ticks = np.arange(world["frames"]) * fps / world["fps"]
    idx = np.minimum(np.floor(ticks + .5).astype(int), len(tracks) - 1)
    aligned = tracks[idx].copy()
    aligned[ticks >= len(tracks)] = np.nan
    # The tracker's 1024x576 coordinates use the upper-left image corner as origin.
    scale = np.array([world["width"] / 1024, world["height"] / 576])
    errors, scores = [], []
    edge = np.zeros(world["frames"], dtype=bool)
    for obj in bodies:
        track = aligned[:, ball_pair_audit.COLORS.index(colors[obj["id"]])]
        expected, radius = draft_world.project(world, obj)
        # A partial silhouette shifts the color centroid. Only score samples
        # with at least 90% visibility, including on the independent target.
        keep = (np.array(world["visibility"][obj["id"]]) >= .9 if "visibility" in world
                else np.ones(world["frames"], dtype=bool))
        error = np.linalg.norm(track[:, :2] * scale - .5 - expected, axis=1)[keep]
        errors.append(error)
        scores.append(np.where(np.isfinite(error), np.exp(-.5 * (error / radius[keep])**2), 0.))
        edge |= keep & (track[:, 3] == 1)
    errors = np.concatenate(errors)
    if not len(errors):
        raise ValueError("No visible samples for motion tracking")
    detected = np.isfinite(errors)
    return dict(motion=float(np.mean(np.concatenate(scores))), coverage=float(detected.mean()),
                center_error_px=float(errors[detected].mean()) if detected.any() else None,
                edge_frames=int(edge.sum()), frames=len(tracks), fps=fps,
                **({"visible_samples": len(errors)} if "visibility" in world else {}))
