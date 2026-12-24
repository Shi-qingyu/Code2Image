"""Synthetic M5 fixtures. No models, user inputs or dataset annotations required."""

from copy import deepcopy
import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from PIL import Image
import pytest

from code2image.genesis_program import compile_program
from code2image.runtime import write_json
from code2image.video import video_writer
from code2image.video_edit import editor, physics
from code2image.video_edit.cache import read
from code2image.video_edit.patch import apply_patch


@pytest.fixture
def source_data():
    def ball(name, x):
        return dict(id=name, dynamic=True, shape="sphere", size=[.5]*3, position=[x, 0, .25],
                    asset=f"/classified/{name}.npz", resting_on="floor")

    scene = dict(frames=96, fps=24, objects=[
        ball("left", -1), ball("right", 1),
        dict(id="floor", dynamic=False, shape="plane", position=[0, 0, 0], size=[5, 5, .1]),
    ])
    program = compile_program("""
body("floor", gs.materials.Rigid, fixed=True)
body("left", gs.materials.Rigid, velocity=[2,-1,0], restitution=.8, mass=.5)
body("right", gs.materials.Rigid)
on_contact("left","right",1, impulse("left",[1,0,0]))
""", scene)
    return scene, program


def patch(*edits):
    return dict(schema_version=1, edits=list(edits))


SPEED = dict(op="scale", object_id="left", frame_index=0, property="initial_velocity", factor=1.2)
ADD = dict(op="add", object_id="middle", clone_from="left", midpoint=["left", "right"], frame_index=0)
REMOVE = dict(op="remove", object_id="right", frame_index=48)


def test_no_op_and_independent_property_edits(source_data):
    scene, program = source_data
    frozen = deepcopy(source_data)
    assert apply_patch(scene, program, patch())[:3] == (scene, program, [])
    _, changed, schedule, diff = apply_patch(scene, program, patch(
        SPEED, dict(SPEED, property="restitution", factor=.5),
        dict(SPEED, property="restitution", frame_index=24, factor=1.25),
        dict(SPEED, object_id="right", property="mass", factor=2., frame_index=25),
    ), masses={"right": .8})
    assert changed["bodies"]["left"]["velocity"] == [2.4, -1.2, 0.]
    assert changed["bodies"]["left"]["restitution"] == .4
    assert diff["changes"][2]["before"] == .4
    assert schedule == [
        dict(op="set", object_id="left", frame_index=24, property="restitution", value=.5),
        dict(op="set", object_id="right", frame_index=25, property="mass", value=1.6),
    ]
    assert source_data == frozen


def test_add_and_remove(source_data):
    scene, program = source_data
    new, updated, schedule, _ = apply_patch(scene, program, patch(ADD))
    obj = new["objects"][-1]
    assert obj["id"] == "middle" and obj["position"] == [0, 0, .25]
    assert obj["asset"] == scene["objects"][0]["asset"] and obj["resting_on"] == "floor"
    assert updated["bodies"]["middle"]["velocity"] == [0, 0, 0] and not schedule
    new, updated, schedule, diff = apply_patch(scene, program, patch(dict(REMOVE, frame_index=0)))
    assert [o["id"] for o in new["objects"]] == ["left", "floor"]
    assert "right" not in updated["bodies"] and updated["events"] == [] and not schedule
    assert diff["dropped_events"] == program["events"]
    assert apply_patch(scene, program, patch(REMOVE))[:3] == (scene, program, [REMOVE])


def test_only_single_compiler_validated_event(source_data):
    event = dict(op="append_event", object_id="left", code="at(2, impulse('left',[1,0,0]))")
    _, updated, _, diff = apply_patch(*source_data, patch(event))
    assert updated["events"][-1]["time"] == 2 and diff["changes"][0]["frame_index"] == 48
    for code in ("import os", "at(1,release('right'))", "at(1,hold('left'))\nat(2,release('left'))"):
        with pytest.raises(ValueError):
            apply_patch(*source_data, patch(dict(event, code=code)))


@pytest.mark.parametrize("invalid", [
    patch(SPEED, SPEED), patch(dict(SPEED, factor=float("nan"))),
    patch(dict(SPEED, frame_index=1)), patch(dict(SPEED, units="cm")),
    patch(dict(SPEED, object_id="floor")), patch(dict(SPEED, property="restitution", factor=2)),
    patch(dict(REMOVE, frame_index=96)), patch(dict(REMOVE, frame_index=False)),
    patch(dict(REMOVE, object_id="missing")), patch(REMOVE, SPEED),
    patch(dict(ADD, object_id="../bad")), patch(dict(ADD, midpoint=["left", "left"])),
    patch(dict(ADD, frame_index=5)),
    patch(dict(op="add", frame_index=0, clone_from="right", object_id="over", position=[1, 0, .25])),
])
def test_invalid_patch_never_mutates_source(source_data, invalid):
    frozen = deepcopy(source_data)
    with pytest.raises(ValueError):
        apply_patch(*source_data, invalid)
    assert frozen == source_data


def test_author_review_and_hard_override(tmp_path, source_data):
    scene, program = source_data
    scene["frames"] = 4
    source, case = tmp_path / "classified", tmp_path / "case"
    for d in (source / "frames", source / "replay/motion", case / "motion", case / "controls"):
        d.mkdir(parents=True)
    write_json(source / "fitted_scene.json", scene)
    write_json(source / "program.json", program)
    (source / "physics.phys").write_text(physics.serialize_program(program))
    write_json(source / "tracks.json", {"tracks": []})
    write_json(source / "inventory.json", {"objects": [dict(id="right", private="classified")]})
    write_json(source / "fit.json", {})
    events = dict(contacts=[], events=[], unfired=[])
    write_json(source / "replay/events.json", events)
    instruction = "From frame 3 onwards, remove the right ball."
    write_json(case / "intent.json", dict(instruction=instruction, candidate_ids=["right"]))
    with video_writer(case / "draft.mp4", 160, 90, 24) as emit:
        for i in range(4):
            pixels = np.full((90, 160, 3), 50*i, np.uint8)
            Image.fromarray(pixels).save(source / f"frames/{i:05d}.png")
            emit(pixels)
            state = {}
            for obj in scene["objects"]:
                key = obj["id"]
                state[key + "__pos"] = obj["position"]
                state[key + "__rot"] = np.eye(3)
            np.savez(source / f"replay/motion/{i:05d}.npz", **state)
            np.savez(case / f"motion/{i:05d}.npz", right__present=i < 2, **state)
            np.savez(case / f"controls/{i:05d}.npz", ids=["right"], masks=[[[int(i < 2)]]])
    args, client = SimpleNamespace(repairs=1, reviews=1), Mock()
    edit = dict(REMOVE, frame_index=2)
    checks = dict(schema_version=1, allowed_fields=["right.presence"], prefix_frames=2,
                  inspect_pairs=[["left", "right"]])
    answer = dict(patch=patch(edit), checks=checks)
    passed = dict(passed=True, source_model_error=False, feedback="No interference")
    replies = [{}, {"review_frames": [1, 2]}, answer, passed, passed]
    client.complete.side_effect = [(json.dumps(item), {}) for item in replies]
    editor.author(args, source, case, case, client)
    assert read(case / "interventions.json") == [edit]
    assert json.loads(client.complete.call_args.args[1])["indices"] == [1, 2]
    write_json(case / "events.json", dict(events, interventions=[edit]))
    review = editor.review(args, source, case, case, client)
    assert review["passed"] and review["prefix_frames"] == 2
    np.savez(case / "controls/00003.npz", ids=["right"], masks=[[[1]]])
    failed = editor.review(args, source, case, case, client)
    assert not failed["passed"] and "still rendered" in failed["feedback"]
    for call in client.complete.call_args_list:
        assert "classified" not in call.args[1]
        assert call.kwargs["image"].exists()


def test_no_ghost_contacts_or_prefix_drift(tmp_path, source_data):
    source, case = tmp_path / "source", tmp_path / "case"
    for folder in (source / "replay/motion", case / "motion", case / "controls"):
        folder.mkdir(parents=True)
    scene, _, _, diff = apply_patch(*source_data, patch(dict(REMOVE, frame_index=1)))
    scene["frames"] = 2
    state = {}
    for obj in scene["objects"]:
        state[obj["id"] + "__pos"] = obj["position"]
        state[obj["id"] + "__rot"] = np.eye(3)
    np.savez(source / "replay/motion/00000.npz", **state)
    np.savez(case / "motion/00000.npz", **state)
    np.savez(case / "motion/00001.npz", right__present=False, **state)
    np.savez(case / "controls/00001.npz", ids=["left", "right"], masks=[[[1]], [[0]]])
    logs = dict(contacts=[dict(pair=["right", "left"], time=.05)], events=[])
    _, _, errors = editor._audit_motion(source, case, scene, diff, logs)
    assert errors and "Contact with removed" in errors[0]
    np.savez(case / "motion/00000.npz", **dict(state, left__pos=[0, 0, 1]))
    _, _, errors = editor._audit_motion(source, case, scene, diff, logs)
    assert errors and "drifted" in errors[0]
