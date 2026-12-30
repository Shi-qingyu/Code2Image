"""Triple projected gravity, then retime the observed clock and crate impact sequence."""

import numpy as np

from motion_api import bbox_center, deepcopy, load_motion, save_motion, time_warp


source = load_motion()
target = deepcopy(source)
gravity = 3.0
t = np.arange(len(source["clock"]))
times = t * np.sqrt(gravity)

# At index 8 the segmented clock briefly includes part of the crate. Estimate
# its bounds from the two neighboring frames before resampling the collision.
clock = source["clock"].copy()
clock[8] = (clock[7] + clock[9]) / 2
target["clock"][:] = time_warp(clock, times)
target["crate"][:] = time_warp(source["crate"], times)

# Fit the clean pre-contact arc. Keep the measured initial vertical velocity
# and scale the quadratic term alone. The crate starts moving after impact.
y = bbox_center(clock)[:, 1]
a, v, _ = np.polyfit(t[:8], y[:8], 2)
free = times < 8
target["crate"][free] = source["crate"][free]
# Preserve the horizontal launch speed and join the earlier impact without
# a single horizontal jump at contact.
blend = np.clip((t[free] - 1) / (9 / np.sqrt(gravity) - 1), 0, 1)
blend = blend**2 * (3 - 2 * blend)
dx = bbox_center(clock[free])[:, 0] - bbox_center(target["clock"][free])[:, 0]
target["clock"][free, 0::2] += ((1 - blend) * dx)[:, None]
height = y[0] + v * t[free] + gravity * a * t[free] ** 2
shift = height - bbox_center(target["clock"][free])[:, 1]
target["clock"][free, 1::2] += shift[:, None]
save_motion(target)
