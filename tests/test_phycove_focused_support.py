"""Grounding checks on the same triangle format as registered SAM 3D meshes."""

from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest

from code2image.video_edit.focused_support import correct_supports


@pytest.fixture
def fixture_scene(tmp_path):
    # Right triangle occupying only half its bounding box. The intended rest
    # position is 7 cm outside the diagonal, yet inside the bounding box.
    mesh = tmp_path / "surface.obj"
    mesh.write_text("v -.5 -.5 .1\nv .5 -.5 .1\nv -.5 .5 .1\nf 1/1/1 2/2/1 3/3/1\n")
    table = dict(
        id="table",
        dynamic=False,
        shape="mesh",
        mesh=str(mesh),
        position=[0.5, 0.5, 0.9],
        size=[1, 1, 0.2],
    )
    ball = dict(
        id="ball",
        dynamic=True,
        shape="sphere",
        resting_on="table",
        position=[0.55, 0.55, 1.1],
        size=[0.2] * 3,
    )
    program = dict(
        bodies=dict(table=dict(fixed=True), ball=dict(fixed=False, velocity=[-0.2, -0.2, 0]))
    )
    return dict(objects=[table, ball], camera_position=[0, 0, 0]), program


def test_outside_mesh_inside_bbox_corrected_once(fixture_scene):
    scene, program = fixture_scene
    before = deepcopy((scene, program))
    corrected, notes = correct_supports(scene, program)
    table, ball = corrected["objects"]
    assert before == (scene, program)
    assert table == scene["objects"][0]
    x, y, z = ball["position"]
    assert x + y <= 0.951 and z == 1.1
    assert ball["depth"] == pytest.approx(np.linalg.norm(ball["position"]))
    (change,) = notes
    assert change["status"] == "corrected"
    assert change["object_id"] == "ball" and change["support_id"] == "table"
    assert change["before"] == [0.55, 0.55, 1.1] and change["after"] == [x, y, z]
    assert np.linalg.norm(change["delta_m"]) <= 0.15
    json.dumps(notes, allow_nan=False)
    again, trace = correct_supports(corrected, program)
    assert again == corrected and trace[0]["status"] == "supported"
    assert trace[0]["surface_z_m"] == pytest.approx(1)


def test_pose_and_scale_apply_to_local_mesh(fixture_scene):
    scene, program = fixture_scene
    table, ball = scene["objects"]
    table.update(rotation=[[0, -1, 0], [1, 0, 0], [0, 0, 1]], mesh_scale=0.5, size=[0.5, 0.5, 0.1])
    ball.update(position=[0.65, 0.5, 1.05])
    result, notes = correct_supports(scene, program)
    assert result == scene and notes[0]["status"] == "supported"
    assert notes[0]["surface_z_m"] == pytest.approx(0.95)


@pytest.mark.parametrize(
    "condition",
    [
        "flight",
        "vertical",
        "falling_off",
        "far",
        "moving",
        "scheduled",
        "tilt",
        "hollow",
        "fill",
        "stack",
        "obstruction",
        "incline",
        "unreadable",
        "aperture",
    ],
)
def test_ambiguous_or_intentional_poses_do_not_move(fixture_scene, condition):
    scene, program = fixture_scene
    table, ball = scene["objects"]
    if condition == "flight":
        ball["position"][2] += 0.05
    elif condition == "vertical":
        program["bodies"]["ball"]["velocity"][2] = -0.5
    elif condition == "falling_off":
        program["bodies"]["ball"]["velocity"] = [0.4, 0.4, 0]
    elif condition == "far":
        ball["position"][:2] = [0.95, 0.95]
    elif condition == "moving":
        program["bodies"]["table"]["fixed"] = False
    elif condition == "scheduled":
        program["events"] = [{"target": "ball"}]
    elif condition == "tilt":
        table["rotation"] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]
    elif condition == "hollow":
        table["hollow"] = True
    elif condition == "fill":
        ball["fill"] = dict(container="table")
    elif condition == "stack":
        scene["objects"].append(dict(ball, id="top", resting_on="ball"))
        program["bodies"]["top"] = dict(fixed=False)
    elif condition == "obstruction":
        scene["objects"].append(
            dict(id="wall", shape="box", size=[0.2, 0.2, 0.5], position=[0.35, 0.35, 1.12])
        )
        program["bodies"]["wall"] = dict(fixed=True)
    elif condition == "incline":
        path = Path(table["mesh"])
        path.write_text(path.read_text().replace("v .5 -.5 .1", "v .5 -.5 -.1"))
    elif condition == "aperture":
        with open(table["mesh"], "a") as stream:
            stream.write("v .5 .5 .1\nv .5 -.3 .1\nv -.3 .5 .1\nf 4 5 6\n")
    else:
        table["mesh"] += ".absent"
    result, notes = correct_supports(scene, program)
    assert result == scene and notes[0]["status"] in ("skipped", "unsupported")
    assert notes[0]["reason"]
