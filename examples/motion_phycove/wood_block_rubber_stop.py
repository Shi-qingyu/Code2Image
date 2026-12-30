"""Advance the wooden block strike and the rubber stop's response together."""

import numpy as np

from motion_api import bbox_center, deepcopy, load_motion, save_motion, time_warp


source = load_motion()
target = deepcopy(source)
block = source["wood_block"]
speed = 1.5
times = speed * np.arange(len(block))
for key in ("wood_block", "yellow_block"):
    target[key][:] = time_warp(source[key], times)

# Preserve the measured launch velocity ratio even with sub-frame deceleration.
launch = bbox_center(block[:2])
offset = launch[0] + speed * (launch[1] - launch[0]) - bbox_center(target["wood_block"][1])
target["wood_block"][1] += np.tile(offset, 2)

# Projected contact must move earlier with the rebound.
def first_contact(tracks):
    return np.flatnonzero(tracks["wood_block"][:, 2] >= tracks["yellow_block"][:, 0])[0]


assert first_contact(target) < first_contact(source)
save_motion(target)
