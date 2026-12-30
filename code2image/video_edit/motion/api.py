"""The per-program 'motion_api' module. The parent owns file I/O and final rendering."""

from copy import deepcopy
from types import ModuleType

import numpy as np
from PIL import Image

from . import causal, curves, data
from .render import render_frame


_OPERATIONS = (
    "bbox_center", "translate", "rotate", "scale", "time_warp", "fit_parabola",
    "adjust_parabola", "continue_ballistic_motion", "bezier_interpolation", "damped_oscillation",
)


class MotionAPI(ModuleType):
    __all__ = (*_OPERATIONS, "deepcopy", "load_motion", "load_info", "get_keypoints",
               "get_object_bbox", "get_object_mask", "render_preview", "resolve_contacts",
               "verify_motion", "save_motion")

    def __init__(self, source, info, masks=None):
        super().__init__("motion_api")
        self._source, self._info, self._masks = source, info, masks
        self.target = None
        self.deepcopy = deepcopy
        for name in _OPERATIONS:
            setattr(self, name, getattr(curves, name))

    def load_motion(self):
        return {key: value.copy() for key, value in self._source.items()}

    def load_info(self):
        return deepcopy(self._info)

    def get_keypoints(self, key, frame=None):
        points = self._source[key]
        if points.ndim != 3:
            raise ValueError(f"{key} is not a keypoint track")
        return (points if frame is None else points[frame]).copy()

    def get_object_bbox(self, key, frame=None):
        values = data.boxes(self._source[key])
        return values if frame is None else values[frame]

    def get_object_mask(self, key, frame):
        """Return an observed binary mask or None for missing segmentation."""
        if key not in self._source or not 0 <= frame < len(self._source[key]):
            raise ValueError("Unknown object or frame")
        if self._masks is None:
            return None
        path = self._masks / key / f"{frame:05d}.png"
        if not path.is_file():
            return None
        with Image.open(path) as image:
            video = self._info["video"]
            if image.size != (video["width"], video["height"]):
                raise ValueError(f"{key}: mask resolution does not match video")
            return np.asarray(image.convert("L")) > 0

    def render_preview(self, target, frame=0, mode="layout"):
        return render_frame(target, self._info, frame, mode=mode)

    def verify_motion(self, target):
        return data.verify_motion(self._source, target, self._info)

    def resolve_contacts(self, target):
        """Return a copy with unsupported passive launches canceled in temporal order."""
        data.check_motion(target, self._info, self._source)
        return causal.resolve(self._source, target, self._info)[0]

    def save_motion(self, target):
        data.check_motion(target, self._info, self._source)
        self.target = {k: target[k].copy() for k in self._source}
