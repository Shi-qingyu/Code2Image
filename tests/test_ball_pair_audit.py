import json

import numpy as np

from code2image.bench import ball_pair_audit
from code2image.video import video_writer


def _video(path, red_x, *, blue=False):
    y, x = np.ogrid[:90, :160]
    with video_writer(path, 160, 90, 4) as write:
        for center in red_x:
            frame = np.full((90, 160, 3), 130, dtype=np.uint8)
            if center is not None:
                frame[(x - center)**2 + (y - 45)**2 <= 12**2] = (220, 20, 20)
            if blue:
                frame[(x - 130)**2 + (y - 45)**2 <= 12**2] = (30, 30, 220)
            write(frame)


def _manifest(folder, name, scene="drop", start=1):
    folder.mkdir()
    row = dict(id=name, scene=scene, applies_from_frame=start,
               simulation_frames=6, simulation_fps=4,
               source_video="a.mp4", edited_video="b.mp4")
    (folder / "manifest.json").write_text(json.dumps([row]))


def test_near_tail_and_absent_ball(tmp_path):
    folder = tmp_path / "pairs"
    _manifest(folder, "01_low_bounce")
    _video(folder / "a.mp4", [50] * 6)
    _video(folder / "b.mp4", [1, None, 50, 50, 50, 50])
    output = tmp_path / "results" / "report.json"
    ball_pair_audit.main([str(tmp_path), "--output", str(output)])
    row = json.loads(output.read_text())["pairs"][0]
    assert row["near_tail_frames"] == 4
    assert "long_near_tail" in row["flags"]
    red = row["clips"]["target"]["red"]
    assert red["edge"] == red["missing"] == 1
    assert red["xy_radius_edge"][1][0] is None


def test_h3_drift_and_one_based_onset(tmp_path):
    for name in ("pairs", "h3_pairs"):
        folder = tmp_path / name
        _manifest(folder, "03_second_bounce", start=3)
        _video(folder / "a.mp4", [40] * 6)
        _video(folder / "b.mp4", [40, 40] + [80] * 4 if name == "pairs" else [80] * 7)
    report = ball_pair_audit.audit(tmp_path)
    assert not report["pairs"][0]["flags"]
    h3 = report["h3_pairs"][0]
    assert h3["before_edit"]["red"]["compared"] == 2
    assert set(h3["flags"]) == {"target.timeline", "red.early_drift", "target.red.drift"}
    assert h3["clips"]["target"]["red"]["vs_simulation"]["compared"] == 6


def test_blue_deletion_is_expected(tmp_path):
    folder = tmp_path / "pairs"
    _manifest(folder, "05_remove_blue", "collision")
    _video(folder / "a.mp4", [40] * 6, blue=True)
    _video(folder / "b.mp4", [40] * 6)
    assert not ball_pair_audit.audit(tmp_path)["pairs"][0]["flags"]


def test_matching_source_alone_is_insufficient(tmp_path):
    folder = tmp_path / "pairs"
    _manifest(folder, "03_second_bounce", start=3)
    for name in ("a.mp4", "b.mp4"):
        _video(folder / name, [50, 50, 50, 55, 60, 65])
    assert ball_pair_audit.audit(tmp_path)["pairs"][0]["flags"] == ["no_visible_effect"]
