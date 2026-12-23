"""Three.js headless projection, rotation and visibility with the optional npm tools."""

import os
from pathlib import Path
import shutil

import imageio_ffmpeg
import numpy as np
import pytest

from code2image.bench import draft_render
from code2image.runtime import write_json


def test_box_occludes_ball_and_turns_edge_on(tmp_path):
    prefix = Path(os.getenv("THREE_DIR", "outputs/draft_renderability/tools"))
    if not shutil.which("node") or not (prefix / "node_modules/three").is_dir():
        pytest.skip("Install the Three.js pilot dependencies or set THREE_DIR")
    identity = np.eye(3).tolist()
    quarter_turn = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    table = dict(id="table", shape="plane", size=[2, 1, .01], color=[170, 140, 120],
                 positions=[[0, 0, 0]]*3, rotations=[identity]*3)
    box = dict(id="block", shape="box", size=[.32, .04, .32], color=[20, 50, 240],
               positions=[[0, -.2, .16]]*3, rotations=[identity, quarter_turn, identity])
    ball = dict(id="ball", shape="sphere", size=[.07]*3, color=[245, 28, 17],
                positions=[[.09, 0, .16], [.09, 0, .16], [.09, -.4, .16]],
                rotations=[identity]*3)
    world = dict(suite="complex", width=256, height=144, frames=3, fps=24,
                 objects=[table, box, ball], K=[[192, 0, 127.5], [0, 192, 71.5], [0, 0, 1]],
                 view=[[1, 0, 0, 0], [0, 0, -1, .2], [0, 1, 0, 1], [0, 0, 0, 1]])
    path, video = tmp_path / "world.json", tmp_path / "three.mp4"
    write_json(path, world)
    draft_render._three(path, video, prefix)
    frames = imageio_ffmpeg.read_frames(str(video))
    next(frames)
    rgb = np.stack([np.frombuffer(f, np.uint8).reshape(144, 256, 3) for f in frames]).astype(int)
    red = rgb[..., 0] - rgb[..., 2] > 90
    blue = rgb[..., 2] - rgb[..., 0] > 90
    # The broad face hides the rear sphere, turning reveals it, and the same
    # face must not occlude the sphere when the sphere moves in front.
    assert not red[0].any() and blue[0, 79, 145]
    assert red[1, 79, 145] and blue[1].sum() < .25 * blue[0].sum()
    assert red[2, 84, 156] and blue[2, 79, 137]
