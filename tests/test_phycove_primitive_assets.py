"""Parametric assets from planning through an edited, independently rendered draft."""

from copy import deepcopy
import json

import numpy as np
import pytest

from code2image import runtime
from code2image.genesis_program import compile_program
from code2image.video_edit import gpt_tasks, primitives
from code2image.video_edit.__main__ import options
from code2image.video_edit.cache import read
from code2image.video_edit.patch import apply_patch
from test_phycove_video_edit_pipeline import PLAN, pilot


def shapes():
    return [
        dict(shape="box", size_m=[.3, .4, .5]),
        dict(shape="sphere", size_m=[.3]*3),
        dict(shape="cylinder", size_m=[.2, .2, .1]),
        dict(shape="capsule", size_m=[.1, .1, .2]),
        dict(shape="ellipsoid", size_m=[.1, .2, .3]),
        dict(shape="compound", parts=[
            dict(shape="box", size=[.2, .1, .1], offset=[0, 0, 0]),
            dict(shape="capsule", size=[.1, .1, .6], offset=[0, 0, .1],
                 rotation_deg=[0, 90, 0], color=[1, 0, 0])])]


@pytest.mark.parametrize("spec", shapes())
def test_mesh_closed_aligned_and_outward(spec, tmp_path):
    plan = primitives.plan_geometry(spec, "compound")
    parts = primitives.body_parts(plan, [0., .5, 1.])
    low, high = primitives.bounds(parts)
    np.testing.assert_allclose(-low, high, atol=1e-8)
    np.testing.assert_allclose(high-low, plan["size_m"])
    for p in parts:
        vertices, faces = primitives.triangulate(p)
        a, b, c = vertices[faces].transpose(1, 0, 2)
        assert np.all(np.sum(np.cross(b-a, c-a)*(a-p["offset"]), axis=1) > 0)
        edges = np.concatenate((faces[:, :2], faces[:, 1:], faces[:, [2, 0]]))
        assert sorted(map(tuple, edges)) == sorted(map(tuple, edges[:, ::-1]))
        np.testing.assert_allclose([vertices.min(0), vertices.max(0)], primitives.bounds([p]), atol=1e-7)
    path = tmp_path / "test.obj"
    primitives.write_obj(path, parts)
    assert path.read_text().count("o part") == len(parts)
    assert path.with_suffix(".mtl").read_text().count("newmtl ") == len(parts)


@pytest.mark.parametrize("spec", [
    dict(shape="sphere", size_m=[1, 2, 3]), dict(shape="capsule", size_m=[1, 1, .1]),
    dict(shape="cylinder", size_m=[.2, .1, 1]), dict(shape="ellipsoid", size_m=[0, 1, 1]),
    dict(shape="box", size_m=[True, 1, 1]), dict(shape="box", size_m=[float("nan"), 1, 1]),
    dict(shape="compound", parts=[dict(shape="box", size=[1]*3, offset=[0]*3, mesh="a.obj")]*2),
    dict(shape="compound", parts=[dict(shape="sphere", size=[1]*3, offset=[0]*3, color=[1,2,3])]*2),
])
def test_invalid(spec):
    with pytest.raises(ValueError):
        primitives.plan_geometry(spec, "compound")


def _patch(*edits):
    return dict(schema_version=1, edits=list(edits))


def test_create_scale_clone_replace():
    floor = dict(id="floor", shape="plane", position=[0]*3, dynamic=False)
    scene = dict(asset_mode="compound", frames=96, fps=24, objects=[floor])
    program = compile_program('body("floor", gs.materials.Rigid, fixed=True)', scene)
    add = dict(op="add", object_id="tool", frame_index=0, geometry=shapes()[-1], mass=.2,
               position=[0, 0, .1], color=[.4, .5, .6], friction=.4, restitution=.5)
    clone = dict(op="add", object_id="copy", frame_index=0, clone_from="tool", position=[1, 0, .1])
    resize = dict(op="scale", property="size", frame_index=0, object_id="copy", factor=2)
    edited, result, _, _ = apply_patch(scene, program, _patch(add, clone, resize))
    _, orig, scaled = edited["objects"]
    assert orig["resting_on"] == scaled["resting_on"] == "floor"
    assert result["bodies"]["tool"]["mass"] == .2
    assert scaled["position"][2] == pytest.approx(.2)
    assert scaled["parts"][1]["size"] == pytest.approx([.2, .2, 1.2])
    np.testing.assert_allclose(scaled["parts"][1]["offset"], np.array(orig["parts"][1]["offset"])*2)
    replace = dict(op="replace_asset", object_id="tool", frame_index=0, asset_from="copy")
    changed, _, _, _ = apply_patch(edited, result, _patch(replace))
    assert changed["objects"][1]["parts"] == scaled["parts"]
    assert orig["parts"][1]["size"][-1] == .6
    with pytest.raises(ValueError, match="penetrates"):
        apply_patch(scene, program, _patch(add, dict(clone, position=[0, 0, .1])))
    with pytest.raises(ValueError):
        apply_patch(dict(scene, asset_mode="primitive"), program, _patch(add))
    with pytest.raises(ValueError):
        apply_patch(dict(scene, asset_mode="sam3d"), program, _patch(add))


def test_creation_inside_a_compound_opening():
    scene = dict(asset_mode="compound", frames=96, fps=24, objects=[])
    program = dict(bodies={}, gravity=[0., 0., -9.81], events=[])
    sides = dict(shape="compound", parts=[
        dict(shape="box", size=[.1, 1., 1.], offset=[x, 0., 0.]) for x in (-.5, .5)])
    wall = dict(op="add", object_id="frame", frame_index=0, geometry=sides,
                position=[0, 0, .5], color=[.4]*3, mass=None, friction=.4, restitution=.1)
    ball = dict(wall, object_id="ball", mass=.25, geometry=shapes()[1])
    edited, body, _, _ = apply_patch(scene, program, _patch(wall, ball))
    assert body["bodies"]["frame"]["fixed"] and len(edited["objects"]) == 2


@pytest.mark.parametrize("mode,spec", [("primitive", shapes()[2]), ("compound", shapes()[-1])])
def test_direct_primitive_scheduler(pilot, monkeypatch, mode, spec):
    # The pilot substitutes Qwen and SAM 3 observations. No SAM 3D installation
    # or GPU is required, even for the actual image plate, asset and MP4 stages.
    p = pilot
    p.cmd.extend(["--asset-mode", mode, "--stop-after", "render", "--width", "64",
                  "--sam3d-config", "/missing/file", "--sam3d-python", "/missing/python"])
    plan = deepcopy(PLAN)
    plan["objects"][0].update(spec, rotation_deg=[0, 0, 30], color=[0., .2, .8])
    p.replies = [plan]
    assert p.cli("--stop-after", "keyframes") == 0
    prior = read(p.src / "keyframes/scene.json")
    body = prior["objects"][0]
    assert body["shape"] == spec["shape"]
    assert prior["asset_mode"] == mode
    assert len(body["parts"]) == (1 if mode == "primitive" else 2)
    assert body["parts"][0]["color"] == [0., .2, .8]
    assert (p.src / "assets/object_000.obj").is_file()
    np.testing.assert_allclose(body["rotation"], primitives.rotation([0, 0, 30]))
    calls = []

    class GPT:
        def complete(self, instructions, prompt, *, image):
            data = json.loads(prompt)
            assert data["objects"][0]["parts"] == body["parts"]
            calls.append(instructions)
            if "intent" not in data:
                assert "kinematic_viscosity" in instructions and "Parts define" in instructions
                result = dict(bodies=dict(
                    floor=dict(fixed=True, material="rigid", friction=.3, restitution=.2),
                    ball=dict(fixed=False, material="rigid", mass=.25, velocity=[1,0,0],
                              angular_velocity=[0]*3, friction=.2, restitution=.6)),
                    assumptions=["Metric size from the object plan."])
            else:
                assert "add explicit geometry" in instructions
                edit = dict(op="scale", property="size", factor=1.2, object_id="ball", frame_index=0)
                result = dict(patch=_patch(edit), checks=dict(schema_version=1, prefix_frames=0,
                              allowed_fields=["ball.size"], inspect_pairs=[]))
            return json.dumps(result), {}

    def simulate(python, module, job, device):
        assert module == "genesis_sim"
        obj = job["scene"]["objects"][0]
        assert obj["parts"][0]["size"][0] == pytest.approx(body["parts"][0]["size"][0]*1.2)
        assert obj["rotation"] == body["rotation"]
        out = job["out"]
        (out / "motion").mkdir()
        for i in range(96):
            np.savez(out / f"motion/{i:05d}.npz", ball__pos=obj["position"], ball__rot=obj["rotation"],
                     floor__pos=[0, 0, 0], floor__rot=np.eye(3))
        runtime.write_json(out / "events.json", dict(interventions=[]))

    monkeypatch.setattr(gpt_tasks, "make_client", lambda args: GPT())
    monkeypatch.setattr(runtime, "run_worker", simulate)
    assert p.cli("--start-at", "program") == 0
    assert p.cli() == 0 and len(calls) == 3
    assert read(p.src / "initial/scene.json")["objects"][0] == body
    assert (p.root / "drafts/secret_scene/hidden_1.mp4").stat().st_size
    assert p.cli("--start-at", "program", "--primitive-fov-y", "50") == 1


def test_cli():
    for mode in ("primitive", "compound"):
        args = options(["run", "--asset-mode", mode, "--stop-after", "assets"])
        assert args.workflow == "direct" and args.out.name == "direct_" + mode
        with pytest.raises(SystemExit):
            options(["run", "--asset-mode", mode, "--workflow", "fitted"])
    assert options(["run"]).asset_mode == "sam3d"
