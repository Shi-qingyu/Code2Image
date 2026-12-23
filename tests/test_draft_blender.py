"""Opt-in Blender integration. Set BLENDER to blender or a Python with bpy."""

import os

import imageio_ffmpeg
import numpy as np
import pytest

from code2image.bench import draft_blender, draft_metrics, draft_render, draft_world
from code2image.runtime import write_json


@pytest.mark.skipif(not os.getenv("BLENDER"), reason="set BLENDER for the Blender integration test")
@pytest.mark.parametrize("mode", draft_blender.ENGINES)
def test_blender_replays_recorded_poses(tmp_path, mode):
    task = next(t for t in draft_world.tasks() if t["id"] == "collision")
    world = draft_world.build(task, tmp_path, width=256, python=None, backend="cpu")
    # Sample both sides of the impact and verify that the same pose indices are used.
    indices = [0, 36, 85]
    world["frames"] = len(indices)
    for obj in world["objects"]:
        for field in ("positions", "rotations"):
            obj[field] = [obj[field][i] for i in indices]
    path = tmp_path / "world.json"
    write_json(path, world)
    video = tmp_path / f"{mode}.mp4"
    draft_blender.render(path, mode, video, os.environ["BLENDER"], samples=4)
    draft_render.verify(video, world)
    if mode == "workbench":
        frames = imageio_ffmpeg.read_frames(str(video))
        next(frames)
        rgb = np.stack([np.frombuffer(f, np.uint8).reshape(-1, 3) for f in frames])
        assert np.ptp(rgb, axis=2).max() < 5
        assert np.count_nonzero(rgb[0] != rgb[-1]) > 300
    else:
        metrics = draft_metrics.measure(world, video)
        assert metrics["coverage"] == 1 and metrics["center_error_px"] < 2
