import json
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import pytest
from PIL import Image

from code2image.bench import ball_render, draft_cpu


def world():
    def body(name, shape, color, positions):
        return dict(id=name, shape=shape, size=[.2]*3, color=color, positions=positions,
                    rotations=[np.eye(3).tolist()]*2)

    return dict(width=160, height=96, frames=2, fps=24, camera_position=[0, -1, .25],
                view=[[1, 0, 0, 0], [0, 0, -1, .25], [0, 1, 0, 1], [0, 0, 0, 1]],
                K=[[128, 0, 79.5], [0, 128, 47.5], [0, 0, 1]],
                objects=[body("table", "plane", [172, 135, 99], [[0, 0, 0]]*2),
                         body("ball", "sphere", [226, 32, 21], [[0, 0, .25], [0, .4, .25]])])


def test_visible_surface_and_fixed_z_range(tmp_path):
    scene = world()
    rear = dict(scene["objects"][1], id="blue", color=[0, 0, 255], positions=[[0, .4, .25]]*2)
    scene["objects"].insert(1, rear)
    rgb = draft_cpu._Shot(scene, "flat", tmp_path).frame(0)
    assert list(rgb[48, 80]) == [226, 32, 21]
    shot = draft_cpu._Shot(scene, "depth", tmp_path)
    near, far = shot.frame(0), shot.frame(1)
    assert near[48, 80, 0] >= 254 and 110 <= far[48, 80, 0] <= 120
    assert near[48, 80, 0] > near[48, 91, 0] > 0
    assert not near[0].any()
    assert np.array_equal(near[..., 0], near[..., 2])


def test_textured_matches_tabletop(tmp_path):
    scene = world()
    bg = np.full((96, 160, 3), 181, np.uint8)
    Image.fromarray(bg).save(tmp_path / "plate.png")
    scene["background"] = "plate.png"
    scene["objects"][0]["position"] = [0, 0, 0]
    original = ball_render.Tabletop(scene, bg)
    expected = original.draw(dict(ball__pos=np.array([0, 0, .25]), ball__rot=np.eye(3)))
    assert np.array_equal(draft_cpu._Shot(scene, "textured", tmp_path).frame(0), expected)


@pytest.mark.parametrize("mode", draft_cpu.MODES)
def test_encode(tmp_path, mode):
    if mode == "opencv":
        try:
            import cv2  # noqa: F401
        except ImportError:
            if not (Path(__file__).resolve().parents[1] / ".venv-sglang/bin/python").exists():
                pytest.skip("OpenCV is optional")
    scene = tmp_path / "world.json"
    scene.write_text(json.dumps(world()))
    path = tmp_path / "clips" / f"{mode}.mp4"
    draft_cpu.render(scene, mode, path)
    frames = imageio_ffmpeg.read_frames(str(path))
    meta = next(frames)
    assert meta["size"] == (160, 96) and meta["fps"] == 24
    a, b = frames
    assert a != b
