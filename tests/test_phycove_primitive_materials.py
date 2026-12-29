"""Material-aware plans, registration, direct initialization and edits."""

from copy import deepcopy
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from code2image.genesis_program import compile_program
from code2image.video_edit import direct, editor, gpt_tasks, interventions, physics, primitive_assets, primitives
from code2image.video_edit.cache import read
from code2image.video_edit.patch import apply_patch
from test_phycove_primitive_planning import assembly, plan
from test_phycove_video_edit_pipeline import INVENTORY, pilot


def properties(material):
    extra = dict(elastic={}, liquid={"kinematic_viscosity": 1.e-6},
                 plastic={"yield_stress": 420.}, sand={"friction_angle": 34.})
    return dict(material=material, density=1000, young=180000 if material == "liquid" else 18000,
                poisson=.3, **extra[material])


def patch(*edits):
    return dict(schema_version=1, edits=list(edits))


def initial(material):
    return dict(fixed=False, velocity=[.2, 0, 0], angular_velocity=[0, 0, 1],
                **properties(material))


def rigid(fixed=True):
    obj = dict(material="rigid", fixed=fixed, friction=.3, restitution=0)
    if not fixed:
        obj.update(mass=.2, velocity=[0]*3, angular_velocity=[0]*3)
    return obj


@pytest.mark.parametrize("material,field", [
    ("elastic", "young"), ("plastic", "yield_stress"),
    ("liquid", "kinematic_viscosity"), ("sand", "friction_angle"),
])
@pytest.mark.parametrize("mode", ["primitive", "compound"])
def test_mpm_plan_to_timed_edit(pilot, mode, material, field):
    raw = assembly() if mode == "compound" else plan(shape="ellipsoid", size_m=[.2, .3, .4])
    raw["objects"][0]["simulation_material"] = material
    pilot.replies = [raw]
    assert pilot.cli("--asset-mode", mode, "--stop-after", "keyframes", "--width", "64") == 0
    prior = read(pilot.src / "keyframes/scene.json")
    assert prior["objects"][0]["simulation_material"] == material
    source = dict(bodies=dict(floor=rigid(), ball=initial(material)), assumptions=["Measured scale"])
    scene, program = direct.decode(source, prior)
    assert program["bodies"]["ball"]["solver"] == "mpm"
    assert program["bodies"]["ball"]["angular_velocity"] == [0, 0, 1]
    assert "gs.materials.MPM." in physics.serialize_program(program)
    source["bodies"]["ball"] = rigid(False)
    with pytest.raises(ValueError, match="planned material"):
        direct.decode(source, prior)

    add = dict(op="add", object_id="extra", frame_index=0,
               geometry=dict(shape="box", size_m=[.2]*3), position=[3, 1, .1], color=[1, 0, 0],
               **properties(material))
    change = dict(op="scale", property=field, object_id="ball", factor=2., frame_index=2)
    remove = dict(op="remove", object_id="ball", frame_index=3)
    out, edited, timeline, _ = apply_patch(scene, program, patch(add, change, remove))
    assert out["objects"][-1]["simulation_material"] == material
    assert edited["bodies"]["extra"]["solver"] == "mpm"
    assert edited["bodies"]["extra"]["velocity"] == [0]*3
    times = interventions.schedule(dict(scene=out, program=edited, interventions=timeline, substeps=8))
    assert times[16][0]["value"] == 2 * properties(material)[field]
    assert times[24][0] == remove
    with pytest.raises(ValueError):
        apply_patch(scene, program, patch(dict(add, mass=.1)))


def vessel_plan(shape, material):
    raw = plan(shape=shape, size_m=[.2, .2, .3], hollow=True, rotation_deg=[0, 0, 40])
    raw["additions"] = [dict(id="contents", appearance="in cup", motion="still",
                             keyframe=0, bbox_2d=[5, 5, 95, 95])]
    raw["objects"].insert(0, dict(raw["objects"][0], id="contents", simulation_material=material,
                                  color=[.1, .3, .9], resting_on=None, fill=dict(
                                      container="ball", section="round" if shape == "cylinder"
                                      else "rectangular", fraction=.6)))
    for field in ("size_m", "rotation_deg", "hollow"):
        del raw["objects"][0][field]
    return raw


@pytest.mark.parametrize("mode,shape,n,material", [
    ("primitive", "cylinder", 17, "liquid"), ("compound", "box", 5, "sand")])
def test_automatic_open_vessel_and_fill(pilot, mode, shape, n, material):
    raw = vessel_plan(shape, material)
    pilot.replies = [raw]
    assert pilot.cli("--asset-mode", mode, "--stop-after", "keyframes", "--width", "64") == 0
    prior = read(pilot.src / "keyframes/scene.json")
    obj, cup, _ = prior["objects"]
    assert cup["hollow"] and len(cup["parts"]) == n and cup["shape"] == "compound"
    view = direct.describe(prior)[1]
    assert view["shape"] == shape and "parts" not in view and view["cavity"] == cup["cavity"]
    assert obj["shape"] == shape and obj["rotation"] == cup["rotation"]
    assert obj["size"] == pytest.approx([.18, .18, .174])
    np.testing.assert_allclose(primitives.bounds(cup["parts"]), [[-.1, -.1, -.15], [.1, .1, .15]])
    assert obj["position"][2] - obj["size"][2]/2 == pytest.approx(
        cup["position"][2] + cup["cavity"]["bottom"])
    assert read(pilot.src / "keyframes/keyframes.json")["motion"]["contents"]["initial_prior"] == "container"

    bodies = dict(floor=rigid(), ball=dict(rigid(False), position=[0, 0, 1], rotation_deg=[0, 90, 0]),
                  contents=initial(material))
    scene, program = direct.decode(dict(bodies=bodies, assumptions=["filled"]), prior)
    np.testing.assert_allclose(scene["objects"][0]["position"], [-.053, 0, 1], atol=1.e-7)
    for target in ("ball", "contents"):
        with pytest.raises(ValueError, match="container/fill"):
            apply_patch(scene, program, patch(dict(op="scale", property="size", object_id=target,
                                                   factor=2, frame_index=0)))
        edited, result, _, _ = apply_patch(scene, program, patch(
            dict(op="remove", object_id=target, frame_index=0)))
        assert all("fill" not in obj for obj in edited["objects"])
        assert len(result["bodies"]) == 2 and target not in result["bodies"]


def test_plan_checks_vessel_and_fill_without_mutation():
    raw = vessel_plan("box", "liquid")
    copy = deepcopy(raw)
    gpt_tasks.parse_plan(raw, INVENTORY, indices=[0], asset_mode="primitive")
    assert raw == copy
    for bad in (dict(shape="cylinder"), dict(rotation_deg=[90, 0, 0]),
                dict(resting_on="contents"), dict(hollow=False)):
        raw = deepcopy(copy)
        raw["objects"][1].update(bad)
        with pytest.raises(ValueError):
            gpt_tasks.parse_plan(raw, INVENTORY, indices=[0], asset_mode="primitive")


def test_fill_without_a_separate_mask(tmp_path):
    (tmp_path / "frames").mkdir()
    frame = Image.new("RGB", (20, 10))
    frame.paste((102, 153, 204), (5, 0, 15, 5))
    frame.save(tmp_path / "frames/00000.png")
    view = dict(keyframe=0, bbox_2d=[250, 0, 750, 500])
    index, color = primitive_assets._observation(tmp_path, dict(fill={"container": "cup"}), view, {}, frame.size)
    assert index == 0 and color == pytest.approx([.4, .6, .8])


@pytest.mark.parametrize("shape,section", [("box", "rectangular"), ("cylinder", "round")])
def test_add_fill_to_upright_empty_vessel(shape, section):
    size = [.2, .2, .3]
    parts, cavity = primitives.open_vessel(shape, size, [.6]*3)
    cup = dict(id="cup", dynamic=False, shape="compound", parts=parts, hollow=True, cavity=cavity,
               size=size, position=[1, 2, .15], rotation=primitives.rotation([0, 0, 37]))
    scene = dict(asset_mode="primitive", fps=24, frames=96, objects=[cup])
    program = compile_program('body("cup", gs.materials.Rigid, fixed=True)', scene)
    add = dict(op="add", frame_index=0, object_id="water", color=[0, .4, .7],
               fill=dict(container="cup", fraction=.6, section=section), **properties("liquid"))
    result, edited, _, diff = apply_patch(scene, program, patch(add))
    water = result["objects"][-1]
    assert water["position"] == pytest.approx([1, 2, .097])
    assert water["size"] == pytest.approx([.18, .18, .174])
    assert water["rotation"] == cup["rotation"]
    assert water["shape"] == shape
    assert edited["bodies"]["water"]["solver"] == "mpm"
    assert diff["changes"][0]["fill"] == add["fill"]
    assert len(scene["objects"]) == 1
    with pytest.raises(ValueError, match="empty"):
        apply_patch(result, edited, patch(dict(add, object_id="duplicate")))
    for f in (-.5, 0, 2, True):
        with pytest.raises(ValueError):
            apply_patch(scene, program, patch(dict(add, fill=dict(add["fill"], fraction=f))))


def test_four_material_example():
    scene = dict(asset_mode="compound", fps=24, frames=96, objects=[
        dict(id="floor", shape="plane", dynamic=False, position=[0]*3)])
    program = compile_program('body("floor", gs.materials.Rigid)', scene)
    example = read(Path(__file__).resolve().parents[1] / "examples/primitive_materials.json")
    _, edited, _, _ = apply_patch(scene, program, example)
    bodies = edited["bodies"]
    assert {b["material"] for b in bodies.values()} == {"rigid", "elastic", "plastic", "liquid", "sand"}
    assert bodies["water"]["velocity"] == [.1, 0, 0]
    assert bodies["rubber"]["angular_velocity"] == [0, 1, 0]


def test_viscosity_anchors():
    edit = dict(op="scale", object_id="coffee", frame_index=0, property="kinematic_viscosity", factor=1.e6)
    instruction = "Increase the coffee's dynamic viscosity to 1e+06 times its original value."
    editor._validate_instruction(instruction, patch(edit))
    for bad in (dict(factor=1.e4), dict(property="young")):
        with pytest.raises(ValueError):
            editor._validate_instruction(instruction, patch(dict(edit, **bad)))
