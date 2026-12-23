import json
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import pytest

from code2image.bench import draft_cpu, draft_geometry


def _world():
    def body(name, shape, size, color, positions):
        return dict(id=name, shape=shape, size=size, color=color, positions=positions,
                    rotations=[np.eye(3).tolist()] * 3)

    return dict(suite="complex", width=128, height=96, fps=24, frames=3,
                K=[[100, 0, 64], [0, 100, 48], [0, 0, 1]], view=np.eye(4).tolist(),
                objects=[body("table", "plane", [5, 5, .1], [130, 100, 80], [[0, 0, 0]]*3),
                         body("ball", "sphere", [.6]*3, [220, 20, 20], [[0, 0, 3]]*3),
                         body("block", "box", [.5, .5, .2], [60, 140, 80],
                              [[0, 0, 2], [.25, 0, 2], [.75, 0, 2]])])


def test_z_buffer_visibility_is_independent_of_object_order():
    world = _world()
    world["objects"].append(dict(world["objects"][1], id="blue", positions=[[0, 0, 5]]*3))
    for _ in range(2):
        result = draft_geometry.visible_fractions(world)
        assert result["ball"] == pytest.approx([0., .5, 1.], abs=.04)
        assert np.all(result["blue"] == 0)
        labels, depth, _ = draft_geometry.Geometry(world).project(2)
        assert not labels[0, 0] and np.isinf(depth[0, 0])
        assert depth[48, 64] == pytest.approx(2.7)
        assert 2.7 < depth[48, 72] < 3
        world["objects"].reverse()


def test_explicit_tracks_include_boxes_and_exclude_other_spheres():
    world = _world()
    world["tracked"] = {"block": "blue"}
    result = draft_geometry.visible_fractions(world)
    assert set(result) == {"block"}
    assert np.all(result["block"] == 1)


def test_camera_and_solids_change_coordinates_together():
    world = _world()
    baseline = draft_geometry.Geometry(world)
    rotation = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    eye = np.array([1, -2, 3])
    world["view"] = np.eye(4)
    world["view"][:3, :3] = rotation
    world["view"][:3, 3] = -rotation @ eye
    for obj in world["objects"]:
        obj["positions"] = np.asarray(obj["positions"]) @ rotation + eye
        obj["rotations"] = rotation.T @ np.asarray(obj["rotations"])
    transformed = draft_geometry.Geometry(world)
    for frame in range(3):
        labels, depth, _ = baseline.project(frame)
        actual, z, _ = transformed.project(frame)
        np.testing.assert_array_equal(actual, labels)
        np.testing.assert_allclose(z, depth)


def test_rotated_box_and_fixed_depth_scale():
    world = _world()
    c = np.sqrt(.5)
    world["objects"][2]["rotations"][0] = [[c, 0, c], [0, 1, 0], [-c, 0, c]]
    shot = draft_cpu._ComplexShot(world, "depth")
    _, depth, _ = shot.geometry.project(0)
    assert depth[48, 64] == pytest.approx(2 - .1 / c)
    assert depth[48, 66] < depth[48, 64] < depth[48, 62]
    near, far = shot.frame(0), shot.frame(2)
    assert np.all(near[0, 0] == 0)
    assert near[48, 64, 0] > far[48, 64, 0] > 0
    with pytest.raises(ValueError, match="Complex"):
        draft_cpu._ComplexShot(world, "gray")


@pytest.mark.parametrize("mode", ["opencv", "flat", "depth"])
def test_complex_encoded_occlusion(tmp_path, mode):
    if mode == "opencv":
        try:
            import cv2  # noqa: F401
        except ImportError:
            if not (Path(__file__).resolve().parents[1] / ".venv-sglang/bin/python").exists():
                pytest.skip("OpenCV is optional")
    path = tmp_path / "world.json"
    path.write_text(json.dumps(_world()))
    mov = tmp_path / f"{mode}.mp4"
    draft_cpu.render(path, mode, mov)
    stream = imageio_ffmpeg.read_frames(str(mov))
    assert next(stream)["size"] == (128, 96)
    first, _, last = [np.frombuffer(data, np.uint8).reshape(96, 128, 3) for data in stream]
    if mode == "depth":
        assert first[48, 64, 0] > last[48, 64, 0] > 0
    else:
        assert first[48, 64].argmax() == 1 and last[48, 64].argmax() == 0
