"""Calibrated CPU drafts must stay isolated from the original experiment."""

import json
import sys
from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest

from code2image.focused_presets import TANK, TRUCK, run_preset
from code2image.runtime import write_json

REMOVE = {"op": "remove", "object_id": "water", "frame_index": 0}
SLIDE = {
    "op": "scale",
    "object_id": "crate",
    "frame_index": 0,
    "property": "friction",
    "factor": 0.25,
}


def prepared(tmp_path, edit, *, bodies=None):
    case = tmp_path / "case"
    case.mkdir()
    write_json(
        case / "scene.json", {"frames": 96, "fps": 24, "source_size": [1280, 720]}
    )
    write_json(case / "patch.json", {"edits": [edit]})
    write_json(case / "program.json", {"bodies": bodies or {}})
    return tmp_path / "source", case, tmp_path / "out"


@pytest.mark.parametrize(
    ("name", "edit", "bodies", "error"),
    [
        ("unknown", SLIDE, {}, "Unsupported"),
        (TANK, REMOVE, {"water": {}}, "water removal"),
        (TANK, {**REMOVE, "frame_index": 5}, {}, "water removal"),
        (TRUCK, {**SLIDE, "property": "mass"}, {}, "cargo friction"),
        (TRUCK, {**SLIDE, "object_id": "truck"}, {}, "cargo friction"),
    ],
)
def test_refuse_incompatible_edit(tmp_path, name, edit, bodies, error):
    paths = prepared(tmp_path, edit, bodies=bodies)
    with pytest.raises(ValueError, match=error):
        run_preset(name, *paths)
    assert not paths[-1].exists()


def test_refuse_overwrite_and_incompatible_source(tmp_path):
    source, case, out = prepared(tmp_path, REMOVE)
    with pytest.raises(ValueError, match="separate"):
        run_preset(TANK, source, case, case)
    write_json(
        case / "scene.json", {"frames": 96, "fps": 30, "source_size": [1280, 720]}
    )
    with pytest.raises(ValueError, match="24 fps"):
        run_preset(TANK, source, case, out)


def test_draft_published_only_after_success(tmp_path, monkeypatch):
    source, case, out = prepared(tmp_path, REMOVE)
    out.mkdir()
    draft = out / "draft.mp4"
    draft.write_bytes(b"previous")

    def render(_source, _scene, _bodies, folder):
        (folder / "draft.mp4").write_bytes(b"new")
        if not source.exists():
            raise RuntimeError("render failed")
        return {"contacts": []}

    monkeypatch.setitem(
        sys.modules, "code2image.focused_presets.tank", SimpleNamespace(run=render)
    )
    with pytest.raises(RuntimeError, match="render failed"):
        run_preset(TANK, source, case, out)
    assert draft.read_bytes() == b"previous"
    assert not (out / "metrics.json").exists()
    source.mkdir()
    metrics = run_preset(TANK, source, case, out)
    assert draft.read_bytes() == b"new"
    assert json.loads((out / "metrics.json").read_text()) == metrics
    assert (metrics["preset"], metrics["frames"], metrics["fps"]) == (TANK, 96, 24)


def test_cargo_pair_friction_changes_only_cargo_motion():
    pytest.importorskip("mujoco")
    pytest.importorskip("cv2")
    pytest.importorskip("scipy")
    from code2image.focused_presets.truck import solve

    def run(mu):
        return solve(
            {
                "crate": {"friction": mu, "mass": 24.0},
                "crate2": {"friction": mu, "mass": 11.0},
            }
        )

    reference, before = run(0.48)
    edited, after = run(0.12)
    assert reference.shape == edited.shape == (96, 3, 12)
    np.testing.assert_allclose(reference[:, 0], edited[:, 0])
    assert not np.allclose(reference[:, 1:, :3], edited[:, 1:, :3])
    for pair in ("crate/deck", "crate2/deck"):
        assert before["contacts"][pair]["mu"] == 0.48
        assert after["contacts"][pair]["mu"] == 0.12


def test_tank_contact_and_projection(tmp_path):
    pytest.importorskip("mujoco")
    pytest.importorskip("cv2")
    from code2image.focused_presets.tank import render, solve, toy_cloud

    # A small cuboid exercises leveling, hull generation, impact and projection
    # without the full SAM 3D asset or any video dataset.
    points = np.array(list(product((-0.025, 0.025), (-0.016, 0.016), (-0.006, 0.006))))
    asset = tmp_path / "car.npz"
    np.savez(
        asset, means=points, colors=np.ones_like(points), opacities=np.ones(len(points))
    )
    pts, rgb, rotation, hull = toy_cloud(asset)
    np.testing.assert_allclose(rotation, np.eye(3), atol=1e-9)
    states, metrics = solve(hull, 0.038, tmp_path)
    assert len(states) == 96
    assert 0.4 < metrics["first_hit_seconds"] < 0.5
    assert metrics["peak_penetration_mm"] < 1
    _, pixels = render(np.zeros((720, 1280, 3), np.uint8), pts, rgb, *states[-1])
    assert pixels > 0
