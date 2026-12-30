"""Make the basketball go through the hoop.

python -m code2image.video_edit motion --program examples/motion_basketball.py \
    --source-motion source_motion.npz --objects objects.json --source-video source.mp4 \
    --instruction "Make the basketball go through the hoop." --out outputs/made_shot
"""

import numpy as np

from motion_api import (
    adjust_parabola, bbox_center, continue_ballistic_motion, deepcopy, fit_parabola,
    load_info, load_motion, save_motion,
)


source = load_motion()
target = deepcopy(source)
events = load_info().get("events", {})
release = events.get("release_frame", 20)
contact = events.get("contact_frame", 55)
ball = source["basketball"]
if not 0 <= release < contact - 1 < len(ball) - 2:
    raise ValueError("Need three flight samples and at least one frame after contact")

start = ball[release, :2]
rim = bbox_center(source["hoop"][contact])
if not (np.isfinite(start).all() and np.isfinite(rim).all()):
    raise ValueError("Select visible release and rim observations")

flight = slice(release, contact + 1)
curve = adjust_parabola(
    fit_parabola(ball[flight, :2]),
    start_point=start,
    end_point=rim,
    descending_at_end=True,
)
shot = target["basketball"]
shot[flight, :2] = curve
shot[contact + 1:, :2] = continue_ballistic_motion(curve, num_frames=len(ball) - contact - 1)

# An occluded source ball may have no radius. Preserve every measured radius.
missing = np.flatnonzero(np.isnan(shot[release:, 2])) + release
if missing.size:
    observed = np.flatnonzero(np.isfinite(ball[:, 2]))
    shot[missing, 2] = np.interp(missing, observed, ball[observed, 2])

assert np.allclose(shot[release, :2], start)
assert np.allclose(shot[contact, :2], rim)
assert shot[contact - 1, 1] < rim[1] < shot[contact + 1, 1]
save_motion(target)
