import numpy as np
import pytest

from code2image.bench import draft_events
from code2image.video import video_writer


def test_occlusion_and_closest_approach_use_source_time(tmp_path):
    path = tmp_path / "collision.mp4"
    y, x = np.ogrid[:144, :256]
    with video_writer(path, 256, 144, 20) as write:
        for i in range(76):
            rgb = np.full((144, 256, 3), [183, 142, 95], np.uint8)
            rgb[35:98, 64:110] = [235, 177, 48]
            if not 15 <= i < 30:
                red_x = 20 + 2 * min(i, 50) + (40 if i >= 30 else 0)
                rgb[(x-red_x)**2 + (y-80)**2 <= 8**2] = [226, 32, 21]
            blue_x = 176 + 2 * max(i - 50, 0)
            rgb[(x-blue_x)**2 + (y-80)**2 <= 8**2] = [21, 80, 211]
            write(rgb)
    world = dict(id="occlusion", frames=84, fps=24,
                 milestones=[dict(name="hidden", time=.7), dict(name="revealed", time=1.6),
                             dict(name="impact", time=2.4)])
    result = draft_events.measure(world, path)
    assert result["event_hidden_s"] == .75
    assert result["event_revealed_s"] == 1.5
    assert result["event_impact_s"] == 2.5
    assert result["event_impact_ref_s"] == 2.4
    assert result["event_impact_delta_s"] == pytest.approx(.1)
    assert result["event_revealed_delta_s"] == pytest.approx(-.1)


def test_disappearance_and_proximity_require_evidence():
    red = np.tile([10., 5., 3., 6.], (40, 1))
    blue = red.copy()
    blue[:, 0] += 6
    red[10:14] = np.nan
    red[32:] = np.nan
    # Same position after dropout, no approach, later track lost.
    assert draft_events._occlusion(red, blue, 24) == {}
    red[:] = np.nan
    assert draft_events._occlusion(red, blue, 24) == {}


def test_tower_descent_requires_a_sustained_crossing():
    blue = np.tile([120., 30., 8., 18.], (30, 1))
    blue[4, 1] = 60
    blue[12:, 1] += 10
    assert draft_events._cap_fall(blue, 24) == {"cap_fall": 12}
    blue[11:15] = np.nan
    assert draft_events._cap_fall(blue, 24) == {}


def test_grayscale_and_manual_events_keep_reference_only(tmp_path):
    path = tmp_path / "gray.mp4"
    with video_writer(path, 128, 72, 24) as write:
        for _ in range(12):
            write(np.full((72, 128, 3), 120, np.uint8))
    for family, name in [("tower", "cap_fall"), ("domino", "first_tip"), ("occlusion", "impact")]:
        world = dict(id=family, frames=12, fps=24, milestones=[dict(name=name, time=.2)])
        result = draft_events.measure(world, path)
        assert result[f"event_{name}_ref_s"] == .2
        assert result[f"event_{name}_s"] is None
        assert result[f"event_{name}_delta_s"] is None
    assert draft_events.measure({"id": "drop"}, path) == {}
