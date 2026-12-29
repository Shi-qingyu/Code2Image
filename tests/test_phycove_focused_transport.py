"""Synthetic projected supports and a moving payload, with arbitrary track IDs."""

import json

import numpy as np
from PIL import Image
import pytest

from code2image.runtime import write_json
from code2image.video_edit import focused_transport as transport


IDS = ("package", "drive_surface", "platform", "hanging_strip")


def conveyor(root, *, mirror=False, ramp=True, speed=2.1, friction=0.17, mass=None):
    actor, belt, support, barrier = IDS
    (root / "initial").mkdir(exist_ok=True)
    scene = dict(
        frames=96,
        fps=24,
        source_size=[640, 360],
        source_K=[[600, 0, 319.5], [0, 600, 179.5], [0, 0, 1]],
        view=[[1, 0, 0, 0], [0, -0.1, -0.995, 0], [0, 0.995, -0.1, 0]],
        objects=[dict(id=actor, size_m=[0.5, 0.28, 0.22])],
    )
    program = dict(
        gravity=[0, 0, -9.81],
        bodies={
            actor: dict(mass=mass, density=180, friction=0.3),
            belt: dict(friction=0.45),
            support: dict(friction=friction),
        },
    )
    write_json(root / "initial/scene.json", scene)
    write_json(root / "initial/program.json", program)
    y, x = np.indices((360, 640))
    profile = np.interp(
        x, [220, 266, 350, 420, 530], [220, 210, 220, 256, 272] if ramp else [220, 210, 220, 229, 242]
    )
    mask = (x >= 220) & (x <= 530) & (y >= profile) & (y < 350)
    Image.fromarray(mask[:, ::-1] if mirror else mask).save(root / "platform.png")
    tracks = []

    def observe(k, i, box):
        a, b, c, d = box
        tracks.append(
            dict(
                id=k,
                frame_index=i,
                status="visible",
                mask_path="platform.png",
                bbox_px=[639 - c, b, 639 - a, d] if mirror else box,
            )
        )

    observe(barrier, 0, [220, 165, 266, 220])
    observe(belt, 0, [220, 210, 350, 260])
    observe(support, 0, [220, 210, 530, 350])
    for i in range(96):
        u = 205 + speed * i
        v = 215 + 0.12 * (u - 243) - 15
        observe(actor, i, [u - 34, v - 19, u + 34, v + 19])
    write_json(root / "tracks.json", {"tracks": tracks})


@pytest.mark.parametrize("mirror", [False, True])
def test_transport_contacts_projection_and_source_independence(tmp_path, mirror):
    pytest.importorskip("mujoco")
    conveyor(tmp_path, mirror=mirror)
    poses, metrics = transport.simulate(tmp_path, *IDS, start_frame=11)
    json.dumps([poses, metrics], allow_nan=False)
    assert len(poses) == 96 and metrics["start_frame"] == 11
    hit = metrics["first_contact_s"]
    assert metrics["contact_time_origin"] == "clip_start"
    assert hit["belt"] == pytest.approx(metrics["solver_start_s"], abs=0.002)
    assert metrics["solver_start_s"] == pytest.approx(11 / 24)
    start = transport._project(np.array(metrics["homography"]), metrics["initial_position_m"])
    np.testing.assert_allclose(start, poses[11]["center_px"])
    assert hit["belt"] < hit["ramp"] < hit["receiver"]
    assert metrics["max_penetration_mm"] < 4
    sign = -1 if mirror else 1
    assert sign * (poses[-1]["center_px"][0] - poses[0]["center_px"][0]) > 180
    assert abs(poses[30]["angle_deg"]) < 0.2
    assert max(sign * p["angle_deg"] for p in poses) > 10
    assert poses[90]["size_px"][0] > poses[10]["size_px"][0]
    # Dropping all detections past the driven belt cannot affect the chute.
    path = tmp_path / "tracks.json"
    last = max(metrics["observations"])
    rows = json.loads(path.read_text())["tracks"]
    write_json(path, {"tracks": [r for r in rows if r["frame_index"] <= last]})
    assert transport.simulate(tmp_path, *IDS, start_frame=11) == (poses, metrics)


def test_transport_responds_to_physical_parameters(tmp_path):
    pytest.importorskip("mujoco")
    conveyor(tmp_path, friction=0.14, mass=5.5)
    low, stats = transport.simulate(tmp_path, *IDS)
    assert stats["mass_kg"] == 5.5
    conveyor(tmp_path, friction=0.45, mass=5.5)
    high, _ = transport.simulate(tmp_path, *IDS)
    assert low[-1]["center_px"][0] > high[-1]["center_px"][0] + 25
    np.testing.assert_allclose(low[30]["center_px"], high[30]["center_px"])
    conveyor(tmp_path, speed=1.5)
    _, slow = transport.simulate(tmp_path, *IDS)
    assert slow["drive_m_s"] < stats["drive_m_s"]


def test_transport_refuses_flat_support_and_missing_motion(tmp_path):
    conveyor(tmp_path, ramp=False)
    with pytest.raises(ValueError, match="No descending ramp"):
        transport.simulate(tmp_path, *IDS)
    conveyor(tmp_path, speed=0)
    with pytest.raises(ValueError, match="Too few clear observations"):
        transport.simulate(tmp_path, *IDS)


def test_reviewed_tracks_do_not_use_barrier_as_surrogate(tmp_path):
    conveyor(tmp_path)
    path = tmp_path / "tracks.json"
    rows = json.loads(path.read_text())["tracks"]
    for row in rows:
        if row["id"] == IDS[0] and row["frame_index"] > 35:
            row["id"] = IDS[3]
    write_json(path, dict(tracks=rows, focused_keyframes={IDS[0]: 30}))
    with pytest.raises(ValueError, match="Too few clear observations"):
        transport.simulate(tmp_path, *IDS)


def test_exit_composite_preserves_prefix_and_does_not_restore_closed_gate(tmp_path, monkeypatch):
    from contextlib import contextmanager

    from code2image.focused_plate import FocusedPlate
    from code2image.video_edit import focused_transport_render as render

    folder = tmp_path / "frames"
    folder.mkdir()
    for name in ("gate", "parcel"):
        (tmp_path / "masks" / name).mkdir(parents=True)
    gate = np.zeros((72, 128), dtype=np.uint8)
    gate[10:44, 20:52] = 255
    parcel = np.zeros_like(gate)
    parcel[28:44, 60:82] = 255
    for i in range(3):
        im = np.full((72, 128, 3), 145, dtype=np.uint8)
        im[gate > 0] = 24
        im[10:44, 20:24] = 78
        if i == 2:
            im[parcel > 0] = (210, 12, 5)
            Image.fromarray(parcel).save(tmp_path / "masks/parcel/00002.png")
        Image.fromarray(gate).save(tmp_path / f"masks/gate/{i:05d}.png")
        Image.fromarray(im).save(folder / f"{i:05d}.png")
    plate = FocusedPlate(tmp_path, ["gate", "parcel"], 128, 72, anchored=["gate"])
    poses = [dict(center_px=[x, 36], angle_deg=0, size_px=[22, 16]) for x in (0, 25, 96)]
    frames = []

    @contextmanager
    def writer(*args):
        yield frames.append

    monkeypatch.setattr(render, "video_writer", writer)
    monkeypatch.setattr(
        render, "simulate", lambda *args, **kwargs: (poses, {"seam_px": [84, 44], "entry_px": [36, 44]})
    )
    job = dict(
        source=tmp_path,
        start=1,
        scene=dict(width=128, height=72, fps=24),
        transport=dict(
            keyframe=2,
            anchor_frame=0,
            body_id="parcel",
            barrier_id="gate",
            support_id="slide",
            belt_id="drive",
            start_frame=1,
        ),
        transport_calibration=None,
    )
    render.run(job, plate, tmp_path)
    assert len(frames) == 3
    np.testing.assert_array_equal(frames[0], plate.original(0))
    assert frames[1][36, 21].tolist() == [78, 78, 78]
    assert frames[1][36, 29, 0] > frames[1][36, 29, 1] + 40
    assert frames[2][20, 37, 0] < 20
    assert frames[2][36, 72].tolist() == [145] * 3
    assert frames[2][36, 96, 0] > 200
