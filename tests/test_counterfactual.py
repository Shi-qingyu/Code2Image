from contextlib import nullcontext
from types import SimpleNamespace

import imageio_ffmpeg
import numpy as np
import pytest

from code2image.bench import ball_render, counterfactual as pairs
from code2image.video import video_writer


def test_replay_without_devices_preserves_the_original(tmp_path):
    args = ["--devices", "", "--replay-motion", str(tmp_path)]
    assert pairs.options(args).out.name == "counterfactual_pairs_v2"
    with pytest.raises(SystemExit):
        pairs.options([*args, "--out", str(tmp_path)])
    clip = pairs.Clip("drop", "source", {}, "gravity([0, 0, -9.81])")
    (tmp_path / "scene.json").write_text("{}")
    (tmp_path / "physics.phys").write_text("gravity([0, 0, -2.45])")
    with pytest.raises(ValueError, match="Stale"):
        pairs._check_run(tmp_path, clip)


def test_replay_uses_world_space_shadows_and_checks_bounds():
    # Resting contact projects outside the original frame.
    angle = np.deg2rad(10)
    c, s = np.cos(angle), np.sin(angle)
    scene = dict(view=[[1, 0, 0, .078], [0, -s, -c, .167], [0, c, -s, .594], [0, 0, 0, 1]],
                 camera_position=[-.078, -.556, .267],
                 K=[[269, 0, 127.5], [0, 269, 71.5], [0, 0, 1]],
                 objects=[dict(id="ball", size=[.0611]*3), dict(id="table", position=[0, 0, 0])])
    bg = np.full((144, 256, 3), 200, np.uint8)
    motion = dict(ball__pos=np.array([-.15, 0., .03055]), ball__rot=np.eye(3))
    with pytest.raises(ValueError, match="outside"):
        ball_render.Tabletop(scene, bg).draw(motion)
    for group in ("drop", "collision"):
        shot = ball_render.Tabletop(ball_render.camera(scene, group), bg)
        frame = shot.draw(motion)
        assert np.array_equal(frame, shot.draw(motion))
        u, v = np.rint(shot.project([-.15, 0, 0])).astype(int)
        assert frame[v, u+16, 0] < 180
        moved = shot.draw(dict(motion, ball__pos=np.array([.12, 0., .03055])))
        assert moved[v, u+16, 0] == 200
        assert np.array_equal(frame[-1], bg[-1])


def test_shared_motion_and_active_range_use_contact_times():
    source = {"contacts": [{"time": .21354}, {"time": 1.08594}]}
    for name, last, expected in [("01_low_bounce", .401, (6, 33)), ("02_low_gravity", 2.279, (1, 61))]:
        target = {"contacts": [{"time": last}]}
        assert pairs._timing(SimpleNamespace(name=name), source, target) == expected
    source = {"contacts": [{"pair": ["ball", "table"], "time": .005},
                           {"pair": ["blue", "ball"], "time": 1.615}]}
    assert pairs._timing(SimpleNamespace(name="04_heavy_blue"), source, {}) == (39, 96)
    target = {"events": [{"fired_at": .515625}]}
    assert pairs._timing(SimpleNamespace(name="03_second_bounce"), {}, target) == (13, 96)


def test_h3_anchors_and_timeline(tmp_path, monkeypatch):
    jobs = [pairs.Clip("collision", name, dict(motion="rolling"), "") for name in
            ("source", "04_heavy_blue", "05_remove_blue", "06_timed_push")]
    for job in jobs:
        folder = job.folder(tmp_path)
        folder.mkdir(parents=True)
        with video_writer(folder / "reference.mp4", 64, 36, 24) as write:
            for i in range(107):
                write(np.full((36, 64, 3), i, np.uint8))
    args = SimpleNamespace(out=tmp_path, model="m", seed=42, steps=50)
    params = {}
    monkeypatch.setattr(pairs.inference, "server", lambda *_: nullcontext("mock"))
    monkeypatch.setattr(pairs.inference, "generate_video",
                        lambda args, url, path, data: params.update({path.parent.name: data}))
    pairs.enhance(args, jobs)
    first = params["source"]["image_reference"]
    assert first.is_file() and first == params["04_heavy_blue"]["image_reference"]
    assert first == params["06_timed_push"]["image_reference"]
    assert first != params["05_remove_blue"]["image_reference"]
    assert "1.00 s" in params["06_timed_push"]["caption"]
    original = params["source"]["reference"]
    aligned = tmp_path / "aligned.mp4"
    pairs._excerpt(original, aligned, pairs.FRAMES)
    assert imageio_ffmpeg.count_frames_and_secs(original)[0] == 107
    assert imageio_ffmpeg.count_frames_and_secs(aligned)[0] == 96
