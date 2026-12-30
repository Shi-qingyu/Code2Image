"""Contact propagation on synthetic image-plane tracks, independent of PhyCoVE data."""

import json

import numpy as np
import pytest

from code2image.video_edit.motion import execution, run
from code2image.video_edit.motion.agent import _with_removals
from code2image.video_edit.motion.api import MotionAPI


FRAMES = np.arange(48)


def _track(x, y=180, *, circle=False, half_height=16):
    x = np.broadcast_to(x, FRAMES.shape)
    y = np.full_like(x, y)
    if circle:
        return np.column_stack((x, y, np.full_like(x, 16))).astype(np.float32)
    return np.column_stack((x - 16, y - half_height, x + 16, y + half_height)).astype(np.float32)


def _pair(*, circle=False):
    # At frame 12 the leading edge of A reaches x=176, the trailing edge of B.
    return {
        "a": _track(64 + 8 * np.minimum(FRAMES, 12), circle=circle),
        "b": _track(192 + 8 * np.maximum(FRAMES - 12, 0), circle=circle),
    }


def _remove_a(source, start=4, locked=()):
    objects = [
        dict(id=key, key=key, category="body", editable=key not in locked,
             representation="bbox" if values.shape[1] == 4 else "center_radius")
        for key, values in source.items()
    ]
    for obj in objects:
        if obj["key"] == "a":
            obj["remove_from"] = start
    video = dict(width=640, height=360, fps=24, num_frames=len(FRAMES))
    api = MotionAPI(source, dict(video=video, objects=objects))
    candidate = api.load_motion()
    candidate["a"][start:] = np.nan
    return api, candidate


def _violations(api, target):
    violations = api.verify_motion(target)["causal"]["violations"]
    assert isinstance(violations, list)
    return violations


@pytest.mark.parametrize("circle", [False, True], ids=["bbox", "center_radius"])
def test_removing_incoming_body_cancels_launch_and_preserves_missing_frames(circle):
    source = _pair(circle=circle)
    source["b"][[2, 35]] = np.nan
    api, candidate = _remove_a(source)
    assert _violations(api, candidate)

    target = api.resolve_contacts(candidate)
    assert target.keys() == source.keys()
    for key in target:
        assert not np.shares_memory(target[key], candidate[key])
    np.testing.assert_array_equal(target["a"], candidate["a"], strict=True)
    expected = _track(192, circle=circle)
    expected[[2, 35]] = np.nan
    np.testing.assert_array_equal(target["b"], expected, strict=True)
    assert not _violations(api, target)

    original = _pair(circle=circle)
    original["b"][[2, 35]] = np.nan
    np.testing.assert_array_equal(source["a"], original["a"])
    np.testing.assert_array_equal(source["b"], original["b"])
    np.testing.assert_array_equal(candidate["b"], original["b"])


def test_removal_propagates_through_two_impacts_in_time_order():
    # B transfers its motion to C at frame 24. Store the tracks in reverse order.
    source = {
        "c": _track(320 + 8 * np.maximum(FRAMES - 24, 0)),
        "b": _track(192 + 8 * np.clip(FRAMES - 12, 0, 12)),
        "a": _pair()["a"],
    }
    api, candidate = _remove_a(source)
    partial = dict(candidate, b=_track(192))
    assert _violations(api, partial)  # C still moves without a push.
    target = api.resolve_contacts(candidate)
    np.testing.assert_array_equal(target["b"], _track(192), strict=True)
    np.testing.assert_array_equal(target["c"], _track(320), strict=True)
    assert not _violations(api, target)


@pytest.mark.parametrize("scenario", ["late", "already_moving", "no_contact", "second_push"])
def test_preserve_motion_when_removal_does_not_explain_launch(scenario):
    source = _pair()
    if scenario == "already_moving":
        # B moves at a constant speed before and after contact at frame 12.
        source["b"] = _track(144 + 4 * FRAMES)
    elif scenario == "no_contact":
        source["b"][:, [1, 3]] += 100
    elif scenario == "second_push":
        # Two separated pushers reach the same tall rectangle simultaneously.
        x = 64 + 8 * np.minimum(FRAMES, 12)
        source["a"] = _track(x, y=160)
        source["d"] = _track(x, y=200)
        source["b"] = _track(192 + 8 * np.maximum(FRAMES - 12, 0), half_height=36)

    api, candidate = _remove_a(source, start=18 if scenario == "late" else 4)
    expected = {key: track.copy() for key, track in candidate.items()}
    assert not _violations(api, candidate)
    target = api.resolve_contacts(candidate)
    for key in expected:
        np.testing.assert_array_equal(target[key], expected[key], strict=True)


def test_contact_resolution_respects_locked_body():
    source = _pair()
    api, candidate = _remove_a(source, locked={"b"})
    target = api.resolve_contacts(candidate)
    np.testing.assert_array_equal(target["b"], _pair()["b"], strict=True)


def test_new_driver_can_replace_the_missing_one():
    source = _pair()
    source["other"] = _track(42, y=10)
    api, target = _remove_a(source)
    target["other"] = source["a"].copy()
    np.testing.assert_array_equal(api.resolve_contacts(target)["b"], source["b"])
    assert not _violations(api, target)


def test_missed_impact_after_a_path_change_and_late_unrelated_edit():
    source = _pair()
    info = _remove_a(source)[0].load_info()
    del info["objects"][0]["remove_from"]
    api = MotionAPI(source, info)
    target = api.load_motion()
    target["a"][:, [1, 3]] += 100
    target["b"][-1] += 1
    assert _violations(api, target)[0]["drivers"] == {"a": "missed"}
    np.testing.assert_array_equal(api.resolve_contacts(target)["b"], _track(192))


def test_retimed_contact_is_flagged_for_review_without_erasing_a_launch():
    source = _pair()
    info = _remove_a(source)[0].load_info()
    del info["objects"][0]["remove_from"]
    api = MotionAPI(source, info)
    target = api.load_motion()
    target["a"] = _track(64 + 4 * np.minimum(FRAMES, 24))
    event, = api.verify_motion(target)["causal"]["events"]
    assert event["response"] == "review" and event["drivers"] == {"a": "retimed"}
    np.testing.assert_array_equal(api.resolve_contacts(target)["b"], source["b"])


def test_generated_removals_cannot_override_permissions():
    info = _remove_a(_pair(), locked={"b"})[0].load_info()
    with pytest.raises(ValueError, match="conflict"):
        _with_removals(info, {"a": 3})
    del info["objects"][0]["remove_from"]
    with pytest.raises(ValueError, match="locked"):
        _with_removals(info, {"b": 0})


def test_agent_must_revise_an_unsupported_launch(tmp_path, monkeypatch):
    source = _pair()
    info = _remove_a(source)[0].load_info()
    del info["objects"][0]["remove_from"]
    out = tmp_path / "agent"

    def execute(root, program, arrays, **kwargs):
        assert not kwargs["trusted"]
        api = MotionAPI(arrays, json.loads((root / "objects.json").read_text()))
        candidate = api.load_motion()
        candidate["a"][4:] = np.nan
        return api.resolve_contacts(candidate) if "resolve_contacts" in program.read_text() else candidate

    def complete(instructions, prompt, *, image):
        state = json.loads(prompt)
        event, = state["info"]["contact_events"]
        assert event["frame"] == 12 and event["receiver"] == "b" and "a" in event["drivers"]
        assert "resolve_contacts" in instructions
        turns = state["turns_left"]
        if turns in (4, 2):
            if turns == 2:
                assert "unsupported" in state["error"]
            expr = "resolve_contacts(target)" if turns == 2 else "target"
            code = f'from motion_api import *\ntarget = load_motion()\ntarget["a"][4:] = float("nan")\nsave_motion({expr})'
            return json.dumps(dict(action="edit", remove_from={"a": 4}, code=code)), {}
        assert 12 in state["candidate"]["preview_indices"]
        assert bool(state["candidate"]["causal"]["violations"]) == (turns == 3)
        return '{"action":"accept"}', {}

    monkeypatch.setattr(execution, "execute", execute)
    # Direct pipeline invocation with a stub completion function and sampled RGB.
    from PIL import Image
    frames = tmp_path / "frames"
    frames.mkdir()
    info["video"]["sample_indices"] = [0, 4, 11, 12, 13, 16, 20, 47]
    for index in info["video"]["sample_indices"]:
        Image.new("RGB", (640, 360)).save(frames / f"{index}.png")
    target = run(frames, "Remove the incoming object from frame index 4.", info, out,
                 source_motion=source, complete=complete, max_turns=4, control=None)
    assert json.loads((out / "acceptance.json").read_text())["program_turn"] == 3
    assert json.loads((out / "objects.json").read_text())["objects"][0]["remove_from"] == 4
    np.testing.assert_array_equal(target["b"], _track(192))
