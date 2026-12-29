"""Source-only sparse initialization uses no renderer, masks, poses or simulation."""

import numpy as np
import pytest

from code2image.runtime import write_json
from code2image.video_edit import keyframe_scene
from code2image.video_edit.cache import read


def _source(root, hidden=(), fill=False):
    # A fixed, oblique camera observing a ball rolling away on a flat floor.
    # The SAM asset is registered midway through the clip, in world axes.
    K = np.array([[600., 0., 320.], [0., 600., 180.], [0., 0., 1.]])
    eye = np.array([0., -4., 2.])
    view = np.eye(4)
    view[:3, :3] = [[1., 0., 0.], [0., -.6, -.8], [0., .8, -.6]]
    view[:3, 3] = -view[:3, :3] @ eye
    positions = np.arange(96)[:, None] / 24 * [0.1, 0.2, 0.] + [0., 0., .15]
    centers = (positions - eye) @ view[:3, :3].T @ K.T
    pixels = centers[:, :2] / centers[:, 2:] + [1., 2.]  # silhouette bias
    ball = dict(id="ball", dynamic=True, resting_on="ground", shape="sphere",
                size=[.3]*3, position=positions[38].tolist(), keyframe=38, asset="ball.npz")
    floor = dict(id="ground", dynamic=False, shape="plane", size=[10., 10., .01],
                 position=[0., 0., 0.])
    objects = [ball, floor]
    if fill:
        objects.insert(0, dict(id="water", dynamic=True, shape="mesh", keyframe=70,
                               position=(positions[38]-[0., 0., .05]).tolist(),
                               size=[.1]*3, fill=dict(container="ball")))
    scene = dict(source_K=K.tolist(), K=(K / 2).tolist(), view=view.tolist(), frames=96,
                 camera_position=eye.tolist(), fps=24, objects=objects, background="background.png")
    rows = [dict(id="ball", frame_index=i, status="unknown" if i in hidden else "visible",
                 center_px=None if i in hidden else pixels[i].tolist(), confidence=.9)
            for i in reversed(range(96))]
    write_json(root / "scene_assets.json", scene)
    write_json(root / "tracks.json", dict(tracks=rows))
    return scene, positions


def test_keyframe_lift_and_compact_hints(tmp_path):
    registered, positions = _source(tmp_path)
    keyframe_scene.initialize(tmp_path, tmp_path)
    scene = read(tmp_path / "scene.json")
    ball, floor = scene["objects"]
    np.testing.assert_allclose(ball["position"], positions[0], atol=1.e-8)
    np.testing.assert_allclose(ball["rotation"], np.eye(3))
    assert ball["asset"] == "ball.npz" and scene["background"] == "background.png"
    assert floor["position"] == [0., 0., 0.]
    assert read(tmp_path / "scene_assets.json") == registered
    assert not (tmp_path / "poses.npz").exists() and not (tmp_path / "visual_replay").exists()
    cue = read(tmp_path / "keyframes.json")["motion"]["ball"]
    assert cue["initial_prior"] == "visible" and cue["frame_zero_observed"]
    assert cue["early_frames"] == [0, 4] and cue["early_velocity"] == [.1, .2, 0.]
    assert len(cue["samples"]) <= 10
    assert {0, 38, 95} <= {s[0] for s in cue["samples"]}
    for i, x, y, z, confidence in cue["samples"]:
        np.testing.assert_allclose([x, y, z], positions[i], atol=1.e-5)
        assert confidence == .9


@pytest.mark.parametrize("first,prior", [(2, "extrapolated"), (22, "first_visible")])
def test_late_entry_and_unseen_fill(tmp_path, first, prior):
    _, positions = _source(tmp_path, hidden=range(first), fill=True)
    keyframe_scene.initialize(tmp_path, tmp_path)
    water, ball, _ = read(tmp_path / "scene.json")["objects"]
    cue = read(tmp_path / "keyframes.json")["motion"]
    assert cue["ball"]["first_visible"] == first and not cue["ball"]["frame_zero_observed"]
    assert cue["ball"]["initial_prior"] == prior
    expected = positions[0] if first == 2 else positions[first]
    np.testing.assert_allclose(ball["position"], expected, atol=1.e-8)
    np.testing.assert_allclose(water["position"], expected - [0., 0., .05], atol=1.e-8)
    assert cue["water"]["initial_prior"] == "container"


def test_missing_early_evidence(tmp_path):
    _source(tmp_path, hidden=range(1, 14))
    keyframe_scene.initialize(tmp_path, tmp_path)
    assert "early_velocity" not in read(tmp_path / "keyframes.json")["motion"]["ball"]
    _source(tmp_path, hidden=[38])
    with pytest.raises(ValueError, match="missing visible asset keyframe"):
        keyframe_scene.initialize(tmp_path, tmp_path)


def test_restore_clear_initial_background_without_copying_foreground(tmp_path):
    from PIL import Image

    scene, _ = _source(tmp_path)
    (tmp_path / "frames").mkdir()
    plate = tmp_path / "background.png"
    Image.new("RGB", (320, 180), "black").save(plate)
    Image.new("RGB", (640, 360), "white").save(tmp_path / "frames/00000.png")
    scene.update(width=320, height=180, source_size=[640, 360], background=str(plate))
    write_json(tmp_path / "scene_assets.json", scene)
    tracks = read(tmp_path / "tracks.json")
    for row in tracks["tracks"]:
        row["bbox_px"] = [20, 100, 80, 160] if not row["frame_index"] else [300, 100, 400, 160]
    write_json(tmp_path / "tracks.json", tracks)
    out = tmp_path / "keyframes"
    out.mkdir()
    keyframe_scene.initialize(tmp_path, out)
    with Image.open(read(out / "scene.json")["background"]) as image:
        assert image.getpixel((180, 60)) == (255, 255, 255)
        assert image.getpixel((25, 60)) == image.getpixel((300, 40)) == (0, 0, 0)
    assert Image.open(plate).getbbox() is None
