"""A timed deletion must have either a complete new initial state or the old schedule."""

from copy import deepcopy

import numpy as np
import pytest

from code2image.runtime import write_json
from code2image.video_edit import focused_start


def removal(tmp_path):
    scene = dict(
        frames=96,
        fps=24,
        camera_position=[0, 0, 10],
        view=np.diag([1, -1, -1, 1]).tolist(),
        source_K=[[100, 0, 80], [0, 100, 60], [0, 0, 1]],
        objects=[
            dict(id="floor", dynamic=False, shape="plane"),
            dict(id="screen", dynamic=True, shape="mesh"),
            dict(
                id="puck",
                dynamic=True,
                shape="box",
                position=[0, 0, 1],
                size=[2, 2, 2],
                resting_on="floor",
            ),
        ],
    )
    program = dict(
        events=[],
        bodies={
            "floor": dict(fixed=True),
            "screen": dict(fixed=False, solver="mpm"),
            "puck": dict(fixed=False, solver="rigid", velocity=[0, 0, 0], angular_velocity=[0, 0, 0]),
        },
    )
    schedule = [dict(op="remove", object_id="screen", frame_index=11)]
    rows = [
        dict(
            id="puck", status="visible", frame_index=i, center_px=[80 + i, 60] if i < 11 else [500, 600]
        )
        for i in range(16)
    ]
    write_json(tmp_path / "tracks.json", dict(tracks=rows))
    return scene, program, deepcopy(schedule), schedule, rows


def test_restart_observed_translation_before_deletion_only(tmp_path):
    scene, program, changes, schedule, _ = removal(tmp_path)
    before = deepcopy((scene, program))
    local, prog, pending, info = focused_start.restart(tmp_path, scene, program, changes, schedule)
    assert (scene, program) == before
    assert local["frames"] == 85 and not pending and info["start_frame"] == 11
    assert [o["id"] for o in local["objects"]] == ["floor", "puck"]
    assert set(prog["bodies"]) == {"floor", "puck"}
    assert info["observations"][0]["frames"] == list(range(5, 11))
    np.testing.assert_allclose(local["objects"][1]["position"], [0.99, 0, 1], atol=1e-9)
    np.testing.assert_allclose(prog["bodies"]["puck"]["velocity"], [2.16, 0, 0], atol=1e-9)


@pytest.mark.parametrize(
    "issue", ["missing", "jump", "angular", "mpm", "support", "mixed", "event", "flight", "tilt"]
)
def test_bad_or_incomplete_boundary_preserves_schedule(tmp_path, issue):
    scene, program, changes, schedule, rows = removal(tmp_path)
    obj = scene["objects"][-1]
    body = program["bodies"]["puck"]
    if issue == "missing":
        rows[10]["status"] = "occluded"
    elif issue == "jump":
        rows[8]["center_px"] = [500, 0]
    elif issue == "angular":
        body["angular_velocity"][2] = 4.0
    elif issue == "mpm":
        body["solver"] = "mpm"
    elif issue == "support":
        obj["resting_on"] = "screen"
    elif issue == "mixed":
        changes.append(dict(op="scale", frame_index=11, object_id="puck"))
    elif issue == "event":
        program["events"] = [dict(target="puck")]
    elif issue == "flight":
        body["velocity"][2] = -1
    elif issue == "tilt":
        scene["objects"][0]["rotation"] = [[1, 0, 0], [0, 0, 1], [0, -1, 0]]
    write_json(tmp_path / "tracks.json", dict(tracks=rows))
    before = deepcopy((scene, program, schedule))
    local, prog, pending, info = focused_start.restart(tmp_path, scene, program, changes, schedule)
    assert (scene, program, schedule) == before == (local, prog, pending)
    assert info["start_frame"] == 0 and info["reason"]


def test_transport_requires_verified_pair_and_single_actor():
    scene = dict(
        objects=[
            dict(id="box", resting_on="drive"),
            dict(id="screen", description="hanging curtain"),
            dict(id="drive", description="conveyor belt", resting_on="slide", dynamic=False),
            dict(id="slide", description="inclined chute", dynamic=False),
        ]
    )
    program = dict(events=[], bodies={"box": dict(material="elastic")})
    plan = dict(dynamic=["box", "screen"])
    changes = [dict(op="remove", object_id="screen", frame_index=11)]
    pairs = [dict(anchor="screen", moving="box", keyframe=42, anchor_frame=1)]
    assert not focused_start.transport_case(scene, changes, program, plan, [])
    result = focused_start.transport_case(scene, changes, program, plan, pairs)
    assert result["body_id"] == "box" and result["keyframe"] == 42 and result["start_frame"] == 11
    plan["dynamic"].append("second")
    assert not focused_start.transport_case(scene, changes, program, plan, pairs)
    plan["dynamic"] = ["box"]
    program["bodies"]["box"]["material"] = "liquid"
    assert not focused_start.transport_case(scene, changes, program, plan, pairs)
