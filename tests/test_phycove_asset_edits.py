"""The same counterfactual geometry must drive both Genesis and 3DGS."""

from copy import deepcopy
import json
import runpy
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from code2image.genesis_program import compile_program
from code2image.video_edit.patch import apply_patch


@pytest.fixture
def source():
    scene = dict(frames=24, fps=24, objects=[
        dict(id="floor", dynamic=False, shape="plane", position=[0, 0, 0], size=[5, 5, .1]),
        dict(id="item", dynamic=True, shape="sphere", position=[1, 0, .1], size=[.2]*3,
             asset="secret/item.npz", resting_on="floor"),
        dict(id="block", dynamic=True, shape="mesh", position=[-1, 0, .3], size=[.2, .4, .6],
             asset="secret/block.npz", mesh="secret/block.obj", resting_on="floor"),
    ])
    program = compile_program("""
body("floor", gs.materials.Rigid, fixed=True)
body("item", gs.materials.Rigid, velocity=[1,0,0], mass=.5)
body("block", gs.materials.MPM.Elastic, angular_velocity=[0,2,0])
""", scene)
    return scene, program


def patch(*edits):
    return dict(schema_version=1, edits=list(edits))


RESIZE = dict(op="scale", object_id="block", frame_index=0, property="size", factor=2)
REPLACE = dict(op="replace_asset", object_id="item", frame_index=0, asset_from="block")
POSE = dict(op="set", object_id="block", frame_index=0, property="initial_position", value=[2, 1, 3])
ROTATE = dict(POSE, property="initial_rotation", value=[[0, 0, 1], [0, 1, 0], [-1, 0, 0]])
SPIN = dict(RESIZE, property="initial_angular_velocity", factor=.5)
GRAVITY = dict(RESIZE, property="gravity", object_id="world", factor=.25)


def test_replace_resize_and_spin_keep_target_identity(source):
    frozen = deepcopy(source)
    scene, program, schedule, diff = apply_patch(*source, patch(
        REPLACE, dict(RESIZE, object_id="item"), dict(POSE, object_id="item",
         property="initial_angular_velocity", value=[0, 3, 0]), SPIN))
    _, item, block = scene["objects"]
    assert source == frozen and schedule == []
    assert item["mesh"] == block["mesh"] and item["asset"] == block["asset"]
    assert item["size"] == [.4, .8, 1.2] and block["size"] == [.2, .4, .6]
    assert item["position"] == [1, 0, .6] and block["position"] == [-1, 0, .3]
    assert item["mesh_scale"] == 2 and item["asset_scale"] == [2]*3
    assert program["bodies"]["item"] == dict(source[1]["bodies"]["item"], angular_velocity=[0, 3, 0])
    assert program["bodies"]["block"]["angular_velocity"] == [0, 1, 0]
    assert diff["changes"][0]["property"] == "asset"
    assert "secret/" not in json.dumps(diff)


def test_worker_scale_and_rotated_support(source, monkeypatch):
    scene, _ = source
    scene["objects"][2]["asset_scale"] = [2., 1., 1.]
    edited, _, _, _ = apply_patch(*source, patch(ROTATE, RESIZE))
    obj = edited["objects"][2]
    assert obj["position"] == pytest.approx([-1, 0, .2])
    assert obj["rotation"] == ROTATE["value"]
    # Use the production workers without loading Genesis, torch, or a CUDA context.
    gs = SimpleNamespace(morphs=SimpleNamespace(Mesh=dict),
                         utils=SimpleNamespace(geom=SimpleNamespace(R_to_quat=lambda R: [1, 0, 0, 0])))
    monkeypatch.setitem(sys.modules, "genesis", gs)
    torch = SimpleNamespace(no_grad=lambda: lambda fn: fn, float32=np.float32,
                            as_tensor=lambda x, dtype, device: np.asarray(x, dtype=dtype))
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.delitem(sys.modules, "code2image.genesis_sim", raising=False)
    monkeypatch.delitem(sys.modules, "code2image.genesis_render", raising=False)
    morph = runpy.run_module("code2image.genesis_sim")["_morph"](obj, False)
    assert morph["scale"] == 2. and morph["file"] == obj["mesh"]
    body = runpy.run_module("code2image.genesis_render")["_Body"]
    local = dict(means=np.ones((1, 3)), covariances=np.eye(3)[None])
    cloud = body(obj, "rigid", local, None, 0)
    np.testing.assert_allclose(cloud.centers, [[4., 2., 2.]])
    np.testing.assert_allclose(cloud.cov[0], np.diag([16., 4., 4.]))


def test_explicit_centre_overrides_resting_height_and_clones_are_independent(source):
    add = dict(op="add", frame_index=0, object_id="copy", clone_from="item", position=[0, 0, .1])
    event = dict(op="append_event", object_id="copy", code="at(.5, impulse('copy', [1,0,0]))")
    edited, program, _, diff = apply_patch(*source, patch(
        add, dict(RESIZE, object_id="copy"), POSE, ROTATE, event))
    _, original, block, clone = edited["objects"]
    assert original["position"][2] == .1 and clone["position"][2] == .2
    assert diff["changes"][0]["position"] == add["position"]
    assert program["events"][0]["target"] == "copy"
    assert clone["asset_scale"] == [2]*3 and "mesh_scale" not in clone
    assert block["position"] == POSE["value"]
    with pytest.raises(ValueError, match="same asset"):
        apply_patch(*source, patch(add, dict(REPLACE, asset_from="copy")))


def test_gravity_changes_world_only(source):
    scene, program = source
    edited, updated, schedule, diff = apply_patch(*source, patch(GRAVITY))
    assert scene == edited and program["gravity"] == [0, 0, -9.81]
    assert updated == dict(program, gravity=[0, 0, -9.81/4])
    assert not schedule and diff["changes"][0]["after"] == updated["gravity"]
    gravity = dict(POSE, object_id="world", property="gravity", value=[0, 0, 0])
    assert apply_patch(*source, patch(gravity))[1]["gravity"] == [0, 0, 0]


def test_world_body_still_accepts_ordinary_properties(source):
    scene, program = source
    scene["objects"][1]["id"] = "world"
    program["bodies"]["world"] = program["bodies"].pop("item")
    mass = dict(GRAVITY, property="mass", factor=2)
    _, updated, _, _ = apply_patch(*source, patch(GRAVITY, mass))
    assert updated["gravity"] == [0, 0, -9.81/4]
    assert updated["bodies"]["world"]["mass"] == 1


@pytest.mark.parametrize("edits", [
    [dict(RESIZE, frame_index=1)], [dict(RESIZE, factor=0)], [dict(RESIZE, factor=float("nan"))],
    [dict(POSE, value=[True, 1, 2])], [dict(ROTATE, value=[[1, 0, 0]]*3)],
    [dict(ROTATE, value=np.diag([1, 1, -1]).tolist())], [dict(ROTATE, frame_index=1)],
    [dict(REPLACE, asset_from="floor")], [dict(REPLACE, mesh="other.obj")],
    [dict(REPLACE, asset_from="../bad")], [dict(REPLACE, frame_index=1)],
    [dict(RESIZE, object_id="item"), REPLACE], [dict(SPIN, object_id="floor")],
    [dict(SPIN, frame_index=1)], [dict(GRAVITY, object_id="item")], [GRAVITY, GRAVITY],
    [dict(GRAVITY, frame_index=1)], [dict(GRAVITY, factor=-1)], [dict(GRAVITY, factor=11)],
])
def test_invalid_geometry_or_gravity_rejected_without_mutation(source, edits):
    old = deepcopy(source)
    with pytest.raises(ValueError):
        apply_patch(*source, patch(*edits))
    assert source == old


def test_dont_resize_fill_separately_from_its_container(source):
    source[0]["objects"][2]["fill"] = dict(container="item")
    with pytest.raises(ValueError, match="container"):
        apply_patch(*source, patch(RESIZE))
