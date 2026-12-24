import json

import numpy as np

from code2image.bench.phycove_cf_proxy import score


def test_static_insertion_signed_projection_and_overshoot():
    def clip(delta):
        video = np.full((96, 19, 33, 3), 100, dtype=np.uint8)
        video[:, -6:, -6:, 0] = 100 + delta
        return video

    source, target = clip(0), clip(80)
    for delta, expected in [(0, 0), (40, 0.5), (80, 1), (-80, -1), (120, 0.5)]:
        result = score(source, target, clip(delta), 0)
        assert result["available"] and result["cf_proxy"] == expected
        assert result["components"]["rgb"]["projection"] == delta / 80
        assert result["components"]["motion"]["score"] is None
        assert result["components"]["foreground"]["score"] is None
        json.dumps(result, allow_nan=False)
    assert score(target, source, source, 0)["cf_proxy"] == 1


def test_motion_inside_one_cell_with_constant_mean_rgb():
    source = np.zeros((96, 36, 64, 3), dtype=np.uint8)
    source[:, 0, 0] = 240
    target = source.copy()
    target[1::2, 0, 0] = 0
    target[1::2, 0, 1] = 240
    result = score(source, target, target, 0)
    assert result["cf_proxy"] == 1
    assert result["components"]["rgb"]["score"] is None
    assert result["components"]["motion"]["score"] == 1
    assert score(source, target, source, 0)["cf_proxy"] == 0


def test_moving_foreground_and_timed_history():
    source = np.zeros((96, 8, 16, 3), dtype=np.uint8)
    early = source.copy()
    for i in range(96):
        early[i, 4, i % 16] = 220
    target = early.copy()
    target[:48] = source[:48]
    target[0, 4, 0] = 35  # The two reference histories can disagree.
    ideal = score(source, target, target, 48)
    assert ideal["cf_proxy"] == 1
    assert ideal["components"]["foreground"]["score"] == 1
    assert score(source, target, source, 48)["cf_proxy"] == 0
    premature = score(source, target, early, 48)
    assert premature["cf_proxy"] < 1
    assert premature["components"]["rgb"]["history_penalty"] > 0


def test_weak_change_and_isolated_flash_are_unscorable():
    source = np.zeros((96, 8, 16, 3), dtype=np.uint8)
    target = source + 2
    target[50] = 200
    for reference in (source, target):
        result = score(source, reference, reference, 0)
        assert result["cf_proxy"] is None
        assert not result["available"]
        assert result["reason"] == "insufficient_reference_change"


def test_last_frame_is_included_and_invalid_inputs_rejected():
    source = np.zeros((96, 8, 16, 3), dtype=np.uint8)
    target = source.copy()
    target[-1] = 160
    assert score(source, target, target, 95)["cf_proxy"] == 1
    for onset in (-1, 96, 1.5):
        with np.testing.assert_raises(ValueError):
            score(source, target, source, onset)
    for candidate in (source[:-1], source[:, :, :-1], source.astype(np.float32)):
        with np.testing.assert_raises(ValueError):
            score(source, target, candidate, 0)
