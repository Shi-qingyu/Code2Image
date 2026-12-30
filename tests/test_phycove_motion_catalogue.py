"""PhyCoVE replay coverage using only source annotations and edit instructions."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from code2image.video_edit.motion import scenes_a, scenes_b, scenes_c, scenes_real
from code2image.video_edit.motion.catalogue import _delta_stats
from code2image.video_edit.motion.data import check_motion
from code2image.video_edit.motion.gallery import write_gallery
from code2image.video_edit.motion.plans import _operation, plan


def test_delta_stats_distinguish_visibility_from_small_edits():
    before = np.array([[0., 1., 2., 3.], [2., 2., 4., 4.]])
    after = before.copy()
    after[0, 0] += 1
    stats = _delta_stats({"a": before}, {"a": after})
    assert stats == dict(max_coordinate_delta_px=1, visibility_frames=0,
                         pixel_change_frames=1, small_change=True)
    after[1] = np.nan
    stats = _delta_stats({"a": before}, {"a": after})
    assert stats["visibility_frames"] == 1 and not stats["small_change"]
    assert stats["pixel_change_frames"] == 2


def test_gallery_embeds_text_and_rejects_traversal(tmp_path):
    row = dict(status="executed", instruction="</script><img src=x>", small_change=True)
    page = write_gallery(tmp_path, dict(cases={"real/example/edit_one": row})).read_text()
    assert row["instruction"] not in page
    assert r"\u003c/script>" in page
    with pytest.raises(ValueError, match="Unexpected PhyCoVE path"):
        write_gallery(tmp_path, dict(cases={"real/../edit_two": row}))


@pytest.mark.parametrize("text,operation,factor", [
    ("remove the ball.", "remove", 0),
    ("simultaneously remove both cups.", "remove", 0),
    ("drain the basin.", "remove", 0),
    ("add a block.", "add", 1),
    ("place a cup on the floor.", "add", 1),
    ("keep two more balls queued behind the first.", "add", 1),
    ("leave the wind off.", "wind", 0),
    ("pour faster so the impact and splashing become stronger.", "flow", 1.5),
    ("reduce the pour rate to zero.", "flow", 0),
    ("increase gravity to 3 times its original value.", "gravity", 3),
    ("double the bump height from 0.1 m to 0.2 m.", "height", 2),
    ("change the initial release height from 4 to 3.", "release", 0.75),
    ("change the wind field speed from 2 to -4.", "wind", -2),
    ("change the elastic modulus from 1e6 Pa to 3e6 Pa.", "stiffness", 3),
    ("increase friction from 0.2 to 0.3.", "drag", 1.5),
    ("reduce viscosity to 0.5 times its original value.", "viscosity", 0.5),
    ("change restitution from 0.4 to 0.6.", "restitution", 1.5),
    ("increase mass from 1 kg to 2 kg.", "mass", 2),
    ("reduce density to 0.7 times its original value.", "density", 0.7),
    ("increase spin speed to 2 times its original value.", "spin", 2),
    ("increase initial velocity to 1.5 times its original value.", "speed", 1.5),
    ("change aim height from 0 m to -0.2 m.", "aim_up", -0.2),
    ("change the contact offset from -0.01 to 0.03.", "aim_side", 0.04),
    ("change initial speed from 0 m/s to 3 m/s.", "launch", 3),
])
def test_operation(text, operation, factor):
    kind, value = _operation(text)
    assert kind == operation
    assert value == pytest.approx(factor)


@pytest.mark.parametrize("text", ["increase speed.", "change color from 1 to 2."])
def test_operation_rejects_missing_or_unknown_edits(text):
    with pytest.raises(ValueError):
        _operation(text)


@pytest.mark.parametrize("split,count", [("simulation", 508), ("real", 25)])
def test_catalogue_covers_every_edit(split, count):
    root = Path(__file__).resolve().parents[1] / "data" / "PhyCoVE"
    if split == "real":
        root = root / "real"
        scenes = scenes_real.SCENES
    else:
        scenes = {**scenes_a.SCENES, **scenes_b.SCENES, **scenes_c.SCENES}
    path = root / "benchmark_manifest.json"
    if not path.is_file():
        pytest.skip(f"No local {split} PhyCoVE manifest")

    manifest = json.loads(path.read_text())
    assert set(scenes) == {row["scene"] for row in manifest["sources"]}
    expected = {(row["scene"], row["case_id"].removeprefix("edit_")) for row in manifest["edits"]}
    assert len(expected) == len(manifest["edits"]) == count
    assert {(scene, key) for scene, (_, bindings) in scenes.items() for key in bindings} == expected

    video = dict(num_frames=96)
    for row in manifest["edits"]:
        case = SimpleNamespace(scene=row["scene"], case_id=row["case_id"],
                               instruction=row["prompts"]["quantitative"]["en"])
        specs, bindings = scenes[case.scene]
        inserted = {key[1:] for names in bindings.values() for key in names.split() if key.startswith("+")}
        tracks = {key: np.tile([0., 0., 4., 4.], (96, 1)) for key in specs if key not in inserted}
        source, info = plan(case, specs, bindings, tracks, {}, video)
        check_motion(source, info)
        edit = info["edit"]
        assert edit["start"] == int(case.instruction.split()[2]) - 1, case
        assert edit["keys"] and set(edit["keys"]) <= source.keys(), case
        assert np.isfinite(edit["factor"]), case
        if edit["operation"] == "add":
            assert source.keys() - tracks.keys() == set(edit["placements"]), case
            assert all(np.isnan(source[k]).all() for k in edit["placements"]), case
        removed = {obj["key"]: obj["remove_from"] for obj in info["objects"] if "remove_from" in obj}
        if edit["operation"] == "remove":
            assert removed == dict.fromkeys(edit["keys"], edit["start"]), case
        elif edit["operation"] == "flow" and edit["factor"] == 0:
            assert removed == {edit["keys"][0]: edit["start"]}, case
        else:
            assert not removed, case


@pytest.fixture
def removal():
    info = dict(video=dict(num_frames=5), objects=[
        dict(key="cup", representation="bbox", remove_from=2),
        dict(key="ball", representation="bbox"),
    ])
    source = {key: np.tile([1., 1., 4., 4.], (5, 1)) for key in ("cup", "ball")}
    source["cup"][0] = np.nan  # Missing source observations must survive the edit.
    target = {key: values.copy() for key, values in source.items()}
    target["cup"][2:] = np.nan
    return target, info, source


@pytest.mark.parametrize("start", [0, 2, 4])
def test_explicit_removal_preserves_history(removal, start):
    target, info, source = removal
    info["objects"][0]["remove_from"] = start
    target["cup"][:start] = source["cup"][:start]
    target["cup"][start:] = np.nan
    check_motion(target, info, source)


@pytest.mark.parametrize("start", [-1, 5, True, 2.0])
def test_invalid_removal_frame(removal, start):
    target, info, source = removal
    info["objects"][0]["remove_from"] = start
    with pytest.raises(ValueError, match="invalid removal frame"):
        check_motion(target, info, source)


def test_removal_does_not_apply_to_other_objects(removal):
    target, info, source = removal
    target["ball"][2:] = np.nan
    with pytest.raises(ValueError, match="ball: edit removed observed coordinates"):
        check_motion(target, info, source)


@pytest.mark.parametrize("frame,box", [
    (1, [np.nan] * 4),              # Removed early.
    (1, [2., 2., 4., 4.]),         # Edited before the specified frame.
    (2, [1., 1., 4., 4.]),         # Removed late.
    (3, [1., np.nan, 4., 4.]),     # Incomplete removal.
    (4, [1., 1., 4., 4.]),         # Reappeared after removal.
])
def test_removal_requires_exact_prefix_and_all_nan_suffix(removal, frame, box):
    target, info, source = removal
    target["cup"][frame] = box
    with pytest.raises(ValueError, match="preserve history and remove from frame"):
        check_motion(target, info, source)
