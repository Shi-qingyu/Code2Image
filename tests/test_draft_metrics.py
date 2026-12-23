import numpy as np
import pytest

from code2image.bench import draft_metrics
from code2image.video import video_writer


def world(n, blue=False):
    def ball(name, x):
        return dict(id=name, shape="sphere", size=[.2]*3, positions=[[x, 0, 1]]*n)

    objects = [ball("ball", -.3)]
    if blue:
        objects.append(ball("blue", .3))
    return dict(width=160, height=90, fps=24, frames=n, objects=objects,
                K=[[100, 0, 79.5], [0, 100, 44.5], [0, 0, 1]], view=np.eye(4))


def test_color_video_rescaled_and_unstretched_tail(tmp_path):
    path = tmp_path / "long.mp4"
    y, x = np.ogrid[:180, :320]
    gray = np.full((180, 320, 3), 140, np.uint8)
    rgb = gray.copy()
    rgb[(x - 99.5)**2 + (y - 89.5)**2 <= 20**2] = [226, 32, 21]
    with video_writer(path, 320, 180, 24) as write:
        for i in range(107):
            write(rgb if i < 96 else gray)
    result = draft_metrics.measure(world(96), path)
    assert result["coverage"] == 1 and result["motion"] > .995
    assert result["center_error_px"] < .4
    assert result["frames"] == 107 and result["fps"] == 24


def test_short_clip_missing_balls_and_edge_count(monkeypatch):
    # Six world frames at 24 fps: four frames at 48 fps only cover the first two.
    tracks = np.full((4, 2, 4), np.nan)
    tracks[0, 0] = [320, 288, 64, 1]  # (49.5, 44.5) in world coordinates
    tracks[0, 1] = [704, 288, 64, 1]
    tracks[2, 0] = [384, 288, 64, 0]  # one world radius to the right
    monkeypatch.setattr(draft_metrics.ball_pair_audit, "_read", lambda path: (48, tracks))
    result = draft_metrics.measure(world(6, blue=True), "short.mp4")
    assert result["coverage"] == .25
    assert result["edge_frames"] == 1
    assert result["center_error_px"] == pytest.approx(10 / 3)
    assert result["motion"] == pytest.approx((2 + np.exp(-.5)) / 12)


def test_no_color_detection_is_not_perfect_motion(tmp_path):
    path = tmp_path / "gray.mp4"
    with video_writer(path, 160, 90, 24) as write:
        write(np.full((90, 160, 3), 90, np.uint8))
    result = draft_metrics.measure(world(1), path)
    assert result["coverage"] == result["motion"] == 0
    assert result["center_error_px"] is None
