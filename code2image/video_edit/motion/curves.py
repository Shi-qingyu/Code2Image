"""NumPy motion primitives in image coordinates (positive y points down)."""

from operator import index

import numpy as np


def _coords(values, width=2):
    values = np.asarray(values, dtype=float)
    if values.shape[-1:] != (width,):
        raise ValueError(f"Expected a final coordinate axis of length {width}")
    return values


def _curve(points, minimum=3):
    points = _coords(points)
    if points.ndim != 2 or len(points) < minimum:
        raise ValueError(f"Expected at least {minimum} points in a (T, 2) array")
    return points


def bbox_center(boxes):
    """Centers of (..., 4) boxes in x1, y1, x2, y2 order."""
    boxes = _coords(boxes, 4)
    return (boxes[..., :2] + boxes[..., 2:]) * 0.5


def translate(xy, offset):
    return _coords(xy) + _coords(offset)


def rotate(xy, angle, origin=(0, 0)):
    """Rotate clockwise by angle radians around origin."""
    origin = _coords(origin)
    delta = _coords(xy) - origin
    x, y = delta[..., 0], delta[..., 1]
    c, s = np.cos(angle), np.sin(angle)
    return origin + np.stack((c * x - s * y, s * x + c * y), axis=-1)


def scale(xy, factor, origin=(0, 0)):
    """Scale about origin with a scalar or broadcastable (sx, sy) factors."""
    origin = _coords(origin)
    return origin + (_coords(xy) - origin) * factor


def time_warp(values, times):
    """Linearly resample axis zero at fractional source frame indices, holding the ends."""
    values = np.asarray(values, dtype=float)
    times = np.asarray(times, dtype=float)
    if not values.ndim or not len(values) or times.ndim != 1 or not np.isfinite(times).all():
        raise ValueError("Expected nonempty frame data and a finite 1D array of times")
    times = times.clip(0, len(values) - 1)
    lo = times.astype(np.intp)
    hi = np.ceil(times).astype(np.intp)
    weight = (times - lo).reshape((len(times),) + (1,) * (values.ndim - 1))
    return (1 - weight) * values[lo] + weight * values[hi]


def fit_parabola(points):
    """Fit constant horizontal velocity and constant vertical acceleration at unit frame steps."""
    points = _curve(points)
    observed = np.isfinite(points).all(axis=1)
    if observed.sum() < 3:
        raise ValueError("A parabola needs at least three observed frames")
    t = np.linspace(0, 1, len(points))
    x = np.polyfit(t[observed], points[observed, 0], 1)
    y = np.polyfit(t[observed], points[observed, 1], 2)
    return np.column_stack((np.polyval(x, t), np.polyval(y, t)))


def adjust_parabola(original_curve, start_point, end_point, descending_at_end=True):
    """Pin the endpoints and retain the fitted curvature when it permits the requested descent."""
    curve = _curve(original_curve)
    endpoints = _coords([start_point, end_point])
    if endpoints.shape != (2, 2) or not np.isfinite(endpoints).all() or not np.isfinite(curve).all():
        raise ValueError("Expected a finite curve and two finite (x, y) endpoints")
    t = np.linspace(0, 1, len(curve))
    # y(t) = linear interpolation - a*t*(1-t) has quadratic coefficient a.
    a = np.polyfit(t, curve[:, 1], 2)[0]
    delta = endpoints[1] - endpoints[0]
    if descending_at_end and (a < 0 or delta[1] + a * t[-2] <= 0):
        # Reserve a positive final step even when the hoop is above the release.
        margin = max(1.0, 0.25 * np.linalg.norm(delta))
        a = max(0.0, (margin - delta[1]) / t[-2])
    result = (1 - t[:, None]) * endpoints[0] + t[:, None] * endpoints[1]
    result[:, 1] -= a * t * (1 - t)
    return result


def continue_ballistic_motion(curve, num_frames):
    """Extrapolate constant second differences, starting one frame after curve[-1]."""
    curve = _curve(curve)
    count = index(num_frames)
    if count < 0:
        raise ValueError("num_frames must be nonnegative")
    velocity = curve[-1] - curve[-2]
    acceleration = velocity - (curve[-2] - curve[-3])
    k = np.arange(1, count + 1, dtype=float)[:, None]
    return curve[-1] + k * velocity + 0.5 * k * (k + 1) * acceleration


def bezier_interpolation(control_points, num_frames):
    """Sample a Bézier curve at uniform parameter intervals including both endpoints."""
    points = _curve(control_points, minimum=2)[None, ...]
    if num_frames < 2:
        raise ValueError("num_frames must be at least two")
    t = np.linspace(0, 1, num_frames)[:, None, None]
    while points.shape[1] > 1:
        points = (1 - t) * points[:, :-1] + t * points[:, 1:]
    return points[:, 0]


def damped_oscillation(t, amplitude, frequency, damping, phase=0.0):
    """Damped sine displacement with frequency in cycles per time unit and phase in radians."""
    t = np.asarray(t, dtype=float)
    return amplitude * np.exp(-damping * t) * np.sin(2 * np.pi * frequency * t + phase)
