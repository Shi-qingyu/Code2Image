import json
import subprocess

import imageio_ffmpeg
import numpy as np
import pytest

from code2image.bench import phycove_noise_metrics as metrics


def test_rgb_mask_thresholds_and_unsigned_inputs():
    source = np.full((96, 1, 4, 3), 255, np.uint8)
    target, draft, output = (source.copy() for _ in range(3))
    target[:, 0, :, 0] = [240, 239, 255, 255]  # RGB mean errors 5, >5, 0, 0.
    draft[:, 0, :, 1] = [180, 0, 181, 255]    # Only the first retained pixel differs by >=25.
    output[:, 0] = [[255, 255, 195], [0, 0, 0], [245, 245, 245], [255, 255, 255]]
    result = metrics._metrics(source, target, draft, output)
    assert result == dict(source_mae=10., source_coverage=.75, conflict_source_mae=20.,
                          draft_motion=None)
    assert metrics._metrics(source, target, draft, source)["source_mae"] == 0


def test_motion_soft_iou_weights_activity_and_rejects_disjoint_changes():
    still = np.zeros((96, 1, 2, 3), np.uint8)
    draft = still.copy()
    draft[48:, 0, 0] = 110
    output = still.copy()
    output[48:, 0, 0] = 60
    score = metrics._metrics(still, still, draft, output)
    assert score["draft_motion"] == .5  # (60 - 10) / (110 - 10)
    assert metrics._metrics(still, still, draft, draft)["draft_motion"] == 1
    delayed = still.copy()
    delayed[50:, 0, 0] = 110
    # Each abrupt change is active for four frames, two of which overlap.
    assert metrics._metrics(still, still, draft, delayed)["draft_motion"] == pytest.approx(2 / 6)
    for clip in (still, output[:, :, ::-1], np.roll(output, 4, axis=0)):
        assert metrics._metrics(still, still, draft, clip)["draft_motion"] == 0


def test_empty_reference_mask_and_motion_floor_are_json_safe():
    source = np.zeros((96, 1, 1, 3), np.uint8)
    output = source.copy()
    output[-1] = 10
    result = metrics._metrics(source, source + 6, source, output)
    assert result == dict(source_coverage=0., source_mae=None, conflict_source_mae=None,
                          draft_motion=None)
    json.dumps(result, allow_nan=False)
    output[-1] = 11
    assert metrics._metrics(source, source, output, output)["draft_motion"] == 1


def test_decode_excludes_h3_tail_and_rejects_truncation(tmp_path):
    def clip(n):
        path = tmp_path / f"{n}.mp4"
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-f", "lavfi", "-i",
                        "color=black:s=320x180:r=24,drawbox=c=white:t=fill:enable='gte(n,96)'",
                        "-frames:v", str(n), "-threads", "1", "-c:v", "libx264", path], check=True)
        return path

    source = clip(96)
    assert metrics.measure(source, source, source, clip(107)) == dict(
        source_mae=0., source_coverage=1., conflict_source_mae=None, draft_motion=None)
    with pytest.raises(ValueError, match="96 frames"):
        metrics.measure(clip(95), source, source, source)
