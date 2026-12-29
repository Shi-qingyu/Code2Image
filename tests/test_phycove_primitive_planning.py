"""Model-free checks of source-only scene planning and mode-specific caching."""

from copy import deepcopy
import json

import pytest

from code2image.video_edit import gpt_tasks
from code2image.video_edit.cache import read
from test_phycove_video_edit_pipeline import INVENTORY, PLAN, pilot


def plan(**geometry):
    value = deepcopy(PLAN)
    value["objects"][0].update(geometry)
    return value


def assembly():
    return plan(shape="compound", rotation_deg=[90, 0, 0], parts=[
        dict(shape="cylinder", size=[.24, .24, .02], offset=[0, 0, 0]),
        dict(shape="sphere", size=[.04]*3, offset=[0, 0, .03], color=[.2, .3, .4]),
    ])


@pytest.mark.parametrize("shape,size", [
    ("box", [.1, .2, .3]), ("ellipsoid", [.1, .2, .3]), ("sphere", [.1]*3),
    ("capsule", [.1, .1, .3]), ("cylinder", [.1, .1, .04]),
])
def test_plans_require_addressing_liquid_hints(shape, size):
    inv = deepcopy(INVENTORY)
    inv["objects"][0]["appearance"] = "A cup filled with water"
    raw = plan(shape=shape, size_m=size, rotation_deg=[0, 90, 0])
    for mode in ("primitive", "compound"):
        with pytest.raises(ValueError, match="register the liquid"):
            gpt_tasks.parse_plan(raw, inv, asset_mode=mode)
        result = gpt_tasks.parse_plan(dict(raw, unresolved_contents={"ball": "already pouring"}),
                                      inv, asset_mode=mode)
        body, ground = result["objects"]
        assert body["rotation_deg"] == [0, 90, 0] and body["size_m"] == size
        assert body["simulation_material"] == ground["simulation_material"] == "rigid"
        assert ground["shape"] == "plane" and "parts" not in body
    with pytest.raises(ValueError):
        gpt_tasks.parse_plan(raw, inv)


def test_compound_is_one_recentered_body():
    raw = assembly()
    body, ground = gpt_tasks.parse_plan(raw, INVENTORY, asset_mode="compound")["objects"]
    assert body["resting_on"] == ground["id"]
    assert body["size_m"] == pytest.approx([.24, .24, .06])
    disk, knob = body["parts"]
    assert disk["offset"] == pytest.approx([0, 0, -.02])
    assert knob["offset"] == pytest.approx([0, 0, .01])
    assert knob["color"] == [.2, .3, .4]
    assert raw == assembly()
    for mode in ("primitive", "sam3d"):
        with pytest.raises(ValueError):
            gpt_tasks.parse_plan(raw, INVENTORY, asset_mode=mode)


@pytest.mark.parametrize("raw", [
    PLAN, plan(shape="mesh", size_m=[1]*3), plan(shape="plane"),
    plan(shape="plane", role="fixed", dynamic=False, resting_on=None),
    plan(shape="box", size_m=[1]*3, role="fixed", dynamic=False, simulation_material="elastic"),
    plan(shape="box", size_m=[1]*3, simulation_material="gas"),
    plan(shape="box", size_m=[1]*3, simulation_material="liquid", hollow=True),
    plan(shape="box", size_m=[1]*3, fill={"container": "floor"}),
    plan(shape="box", size_m=[1]*3, parts=[]),
    plan(shape="compound", parts=[dict(shape="box", size=[1]*3, offset=[0]*3)]),
])
def test_rigid_plan_rejects_invalid_geometry(raw):
    with pytest.raises(ValueError):
        gpt_tasks.parse_plan(raw, INVENTORY, asset_mode="compound")


def test_review_retains_orientation_anchors(pilot):
    pilot.replies = [dict(review=dict(frames=[12, 14], objects=["unclear orientation"])), assembly()]
    assert pilot.cli("--asset-mode", "compound", "--stop-after", "scene") == 0
    assert json.loads(pilot.requests[1])["indices"] == [0, 12, 14]


def test_scene_mode_changes_replan_but_reuse_observations(pilot, monkeypatch):
    pilot.cmd.extend(["--workflow", "direct", "--stop-after", "scene", "--repairs", "1"])
    sent = []
    original = gpt_tasks.gpt.Client.complete

    def capture(client, instructions, *args, **kwargs):
        sent.append(instructions)
        return original(client, instructions, *args, **kwargs)

    monkeypatch.setattr(gpt_tasks.gpt.Client, "complete", capture)
    pilot.replies = [PLAN, assembly(), plan(shape="cylinder", size_m=[.15, .15, .1]), assembly()]
    assert pilot.cli() == 0
    assert pilot.cli("--asset-mode", "primitive") == 0
    assert read(pilot.src / "scene_plan.json")["objects"][0]["shape"] == "cylinder"
    assert "Validation error" in pilot.requests[2]
    assert pilot.cli("--asset-mode", "compound", "--start-at", "assets", "--stop-after", "assets") == 1
    assert pilot.cli("--asset-mode", "compound") == 0
    assert pilot.cli("--asset-mode", "compound") == 0
    assert read(pilot.src / ".stages/scene.json")["config"]["asset_mode"] == "compound"
    body = read(pilot.src / "scene_plan.json")["objects"][0]
    assert body["shape"] == "compound" and body["size_m"] == pytest.approx([.24, .24, .06])
    assert pilot.calls == ["prepare", "observe", "track"]
    assert len(sent) == 4 and sent[0] == gpt_tasks.INSTRUCTIONS
    assert "capsule" in sent[1] and '"compound"' not in sent[1]
    assert '"compound"' in sent[-1] and '"offset"' in sent[-1]
