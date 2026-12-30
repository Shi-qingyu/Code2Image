"""Double the rolling orange's launch speed with the same decay time on the blanket."""

import numpy as np

from motion_api import deepcopy, load_motion, save_motion


source = load_motion()
target = deepcopy(source)
ball = source["orange_a"]
xy = ball[:, :2].astype(float)
# Smooth the horizontal displacement to avoid doubling detector jitter at rest.
x = np.convolve(np.pad(xy[:, 0], 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid")
x[:2] = xy[:2, 0]
extra = x - x[0]
edited = target["orange_a"]
edited[:, 0] = x + extra

# Retain the observed small vertical bounces. Project the extra travel along
# the launch direction, easing into the shallower slope of the flat blanket.
dx, dy = xy[1] - xy[0]
slope = (np.median(xy[-12:, 1]) - xy[0, 1]) / np.median(extra[-12:])
weight = np.exp(-np.maximum(0, extra - dx) / (2 * abs(dx)))
edited[:, 1] = xy[:, 1] + extra * (weight * dy / dx + (1 - weight) * slope)
assert np.allclose(edited[1, :2] - edited[0, :2], 2 * (xy[1] - xy[0]))
save_motion(target)
