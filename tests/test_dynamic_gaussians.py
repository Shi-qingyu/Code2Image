import json

import numpy as np
import pytest

from code2image.appearance import dense_cloud, sparse_cloud
from code2image.dynamic_gaussians import describe, load_dynamic, save_dynamic
from code2image.physics import Trajectory
from code2image.scene import parse_scene


def test_dynamic_round_trip(tmp_path):
    scene = parse_scene({"frames": 2, "fps": 30, "objects": [
        {"id": "小车", "position": [0, 0, 1], "gaussians": [
            {"position": [1, 0, 0], "scale": [.1, .2, .3], "opacity": .6, "color": [1, 0, 0]},
            {"position": [-1, 0, 0], "scale": [.1] * 3, "color": [0, 1, 0]}]},
        {"id": "floor", "static": True, "position": [0, 0, -.1],
         "gaussians": [{"scale": [2, 2, .1]}]},
    ]})
    mobile = sparse_cloud(scene.objects[0])
    floor = dense_cloud(scene.objects[1], 32, np.random.default_rng(0))
    positions = np.tile([o.position for o in scene.objects], (2, 1, 1))
    rotations = np.tile([o.rotation for o in scene.objects], (2, 1, 1))
    positions[1, 0] = [2, 3, 1]
    rotations[1, 0] = [0, 0, np.sqrt(.5), np.sqrt(.5)]
    tr = Trajectory(positions, rotations, np.zeros_like(positions), np.zeros_like(positions), [])
    path = tmp_path / "dynamic.npz"
    save_dynamic(path, scene, [mobile, floor], tr)
    with np.load(path, allow_pickle=False) as archive:
        assert archive["means"].shape == (2 + len(floor.means), 3)
        assert archive["offsets"].tolist() == [0, 2, 2 + len(floor.means)]
    replay = load_dynamic(path)
    assert replay.ids == ("小车", "floor") and replay.fps == 30
    expected = mobile.transform([2, 3, 1], np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]]))
    whole = replay.frame(1)
    moved = replay.frame(1, "小车")
    static = replay.frame(0, "floor")
    for key in ("means", "covariances", "colors", "opacities"):
        np.testing.assert_allclose(getattr(moved, key), getattr(expected, key), atol=1e-12)
        np.testing.assert_array_equal(getattr(replay.frame(1, "floor"), key), getattr(static, key))
        np.testing.assert_array_equal(getattr(whole, key)[:2], getattr(moved, key))
        np.testing.assert_array_equal(getattr(whole, key)[2:], getattr(static, key))
    np.testing.assert_array_equal(static.colors, floor.colors)
    with pytest.raises(ValueError, match="match"):
        save_dynamic(path, scene, [mobile], tr)


def test_description_projects_initial_pose_and_clips_to_image():
    def obj(name, x=0, y=0, opacity=1):
        return {"id": name, "position": [x, y, 0], "rotation": [0, 0, 1, 1],
                "gaussians": [{"scale": [.25, .5, .25], "color": [.2, .4, .6],
                               "opacity": opacity}]}

    scene = parse_scene({
        "width": 200, "height": 200,
        "camera": {"eye": [0, -5, 0], "target": [0, 0, 0], "fov_y": 90},
        "objects": [obj("center"), obj("edge", x=5), obj("outside", x=10),
                    obj("behind", y=-10), obj("clear", opacity=0)],
    })
    info = describe(scene, [sparse_cloud(o) for o in scene.objects])
    assert json.loads(json.dumps(info, allow_nan=False)) == info
    assert info["center"] == {
        "count": 1, "local_bounds_m": [[-.25, -.5, -.25], [.25, .5, .25]],
        "mean_rgb": [.2, .4, .6], "bbox_2d": pytest.approx([450, 475, 550, 525], abs=1),
    }
    assert info["edge"]["bbox_2d"][2] == 1000
    for name in ("outside", "behind", "clear"):
        assert info[name]["bbox_2d"] is None
