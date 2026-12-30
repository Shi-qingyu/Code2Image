"""CPU checks for instruction-first perception without loading external models."""

import argparse
import json
from pathlib import Path

import numpy as np
import pytest

from code2image import runtime
from code2image.mspr import perception
from code2image.video import video_writer
from code2image.video_edit import planning, tracking
from code2image.video_edit.cache import read

DOT = dict(id="dot", roles=["prototype"], appearance="blue disk", motion="still",
           keyframe=0, bbox_2d=[100, 200, 200, 400])
LEDGE = dict(id="ledge", roles=["reference", "support"], appearance="white ledge",
             motion="still", keyframe=95, bbox_2d=[50, 400, 950, 500])
ADD = dict(objects=[DOT, LEDGE], new_object=True, ambiguity="")


@pytest.mark.parametrize("bad", [
    dict(keyframe=8),
    dict(observations=[dict(frame_index=9, bbox_2d=[1, 2, 3, 4])]),
    dict(bbox_2d=[50, 10, 1001, 80]),
    dict(roles=[]), dict(roles=["invented"]), dict(roles=["target", "target"]),
    dict(mass=1), dict(id="../hidden"),
])
def test_grounding_validates_roles_boxes_and_displayed_frames(bad):
    with pytest.raises(ValueError):
        perception._decode(dict(ADD, objects=[dict(DOT, **bad)]), [0, 95])


def test_existing_edit_requires_a_visible_target():
    with pytest.raises(ValueError, match="target"):
        perception._decode(dict(ADD, new_object=False), [0, 95])
    target = dict(DOT, roles=["target", "interactor"])
    inv, grounding = perception._decode(dict(ADD, objects=[target], new_object=False), [0])
    assert inv == planning.normalize_inventory(inv)
    assert "roles" not in inv["objects"][0]
    assert grounding["objects"][0]["roles"] == target["roles"]


@pytest.mark.parametrize(("opening", "closing", "kind"), [
    ("```json\n", "\n```", "extract_fenced_json"),
    ("```JSON\r\n", "\r\n```", "extract_fenced_json"),
    ("```\n", "\n```", "extract_fenced_json"),
    ("", "", "strip_prose_prefix"),
])
def test_explanation_before_one_grounding_answer(opening, closing, kind):
    prefix = "A possible range is [1, 2, 3, 4].\n\nFinal answer:\n"
    answer = json.dumps(dict(ADD, ambiguity='The label reads "A {B}".'))
    expected = perception.parse_grounding(answer, [0, 95])
    inv, grounding, changes = perception.parse_grounding(prefix + opening + answer + closing, [0, 95])
    assert (inv, grounding) == expected[:2]
    assert changes == [dict(kind=kind, prefix_chars=len(prefix))]
    assert perception.parse_grounding(opening + answer + closing, [0, 95]) == expected


def test_grounding_never_selects_between_candidates_or_unwraps_an_array():
    answer = json.dumps(ADD)
    block = "```json\n" + answer + "\n```"
    for malformed in ("", "Only prose", "Prefix: " + block + block, answer + "\n" + block,
                      "Prefix: " + answer + "\n" + answer, "Prefix: [" + answer + "]",
                      "Prefix: " + block + " trailing text", "Prefix: " + block[:-3],
                      'Prefix: {"unfinished": ' + block, "Prefix: " + block.replace("json", "python")):
        with pytest.raises(ValueError):
            perception.parse_grounding(malformed, [0, 95])


def test_fenced_explanation_cannot_bypass_grounding_checks():
    raw = dict(ADD, objects=[dict(DOT, keyframe=9)])
    with pytest.raises(ValueError, match="unseen"):
        perception.parse_grounding("Analysis\n```json\n" + json.dumps(raw) + "\n```", [0, 95])


def test_explanation_and_existing_normalizations_compose():
    obs = dict(frame_index=95, bbox_2d=[15, 25, 35, 45])
    raw = dict(ADD, objects=[dict(DOT, observations=[dict(obs, note="later")])])
    text = "Details\n```json\n" + json.dumps(raw)[:-1] + "\n```"
    _, result, changes = perception.parse_grounding(text, [0, 95])
    assert result["objects"][0]["observations"] == [obs]
    assert [c["kind"] for c in changes] == ["extract_fenced_json", "insert_closer", "ignore_note"]


@pytest.mark.parametrize("missing", [None, "]", "}"])
def test_single_qwen_receipt_preserves_original_and_clean_boxes(tmp_path, monkeypatch, missing):
    obs = dict(frame_index=95, bbox_2d=[460, 380, 550, 450])
    raw = dict(ADD, objects=[dict(DOT, observations=[dict(obs, note="late") if missing != "]" else obs])])
    text = json.dumps(raw)
    if missing == "]":
        text = text.replace("450]", "450")
    if missing == "}":
        text = text[:-1]
    response = "```json\n" + text + "\n```"
    calls = []

    def generate(*args):
        calls.append(args)
        return response, {}

    monkeypatch.setattr(perception.vlm_worker, "load_local", lambda _: None)
    monkeypatch.setattr(planning, "_generate", generate)
    perception._ground(dict(out=tmp_path, model="qwen", seed=42, instruction="Copy it",
                            indices=[0, 95], frames=[]))
    receipt = read(tmp_path / "attempts/ground/000.json")
    assert len(calls) == 1 and receipt["selected"] and receipt["output"] == response
    changes = receipt["normalization"]
    assert [x["token"] for x in changes if x["kind"] == "insert_closer"] == ([missing] if missing else [])
    assert any(x["kind"] == "ignore_note" for x in changes) == (missing != "]")
    for name in ("inventory", "grounding"):
        assert read(tmp_path / f"{name}.json")["objects"][0]["observations"] == [obs]


@pytest.mark.parametrize("bad", [
    dict(note=True), dict(extra="ignore me"), dict(frame_index=43),
    dict(bbox_2d=[1, 2, 3]), dict(bbox_2d=[1, 2, 3, 1001]),
])
def test_format_recovery_never_bypasses_validation(bad):
    obs = dict(frame_index=95, bbox_2d=[1, 2, 3, 4], note="late")
    obs.update(bad)
    raw = dict(ADD, objects=[dict(DOT, observations=[obs])])
    with pytest.raises(ValueError):
        perception.parse_grounding(json.dumps(raw)[:-1], [0, 95])


def test_reject_multiple_missing_tokens_and_missing_values(tmp_path, monkeypatch):
    for text in (json.dumps(ADD)[:-2], json.dumps(ADD).replace("100, 200", "100 200"), '{"objects":'):
        with pytest.raises(json.JSONDecodeError):
            perception.parse_grounding(text, [0, 95])
    monkeypatch.setattr(perception.vlm_worker, "load_local", lambda _: None)
    monkeypatch.setattr(planning, "_generate", lambda *args: ("{", {}))
    with pytest.raises(ValueError):
        perception._ground(dict(out=tmp_path, model="qwen", seed=42, instruction="Copy it",
                                indices=[0, 95], frames=[]))
    receipt = read(tmp_path / "attempts/ground/000.json")
    assert not receipt["selected"] and receipt["output"] == "{" and receipt["error"]


@pytest.mark.parametrize("missing", [False, True])
def test_instruction_frontend_anonymous_workers_and_persistent_assets(tmp_path, monkeypatch, missing):
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-video", type=Path)
    parser.add_argument("--instruction")
    parser.add_argument("--out", type=Path)
    perception.add_arguments(parser)
    video = tmp_path / "secret_clip.mp4"
    source = tmp_path / "secret_scene"
    edit = "Add a copy of the disk at the right end of the ledge."
    args = parser.parse_args(["--source-video", str(video), "--instruction", edit,
                              "--qwen-devices", "1,2", "--sam3-devices", "3",
                              "--sam3d-device", "4", "--width", "160"])
    frame = np.zeros((90, 160, 3), np.uint8)
    frame[18:36, 16:32, 2] = 220
    frame[36:45, 8:152] = 240
    with video_writer(video, 160, 90, 24) as emit:
        for _ in range(96):
            emit(frame)

    def generate(loaded, system, prompt, frames, indices):
        assert json.loads(prompt) == {"instruction": edit, "allowed_indices": indices}
        assert "prototype" in system and "reference" in system
        assert len(frames) == 96 and indices[0] == 0 and indices[-1] == 95
        return json.dumps(ADD), {}

    def segment(index, image, boxes):
        for left, top, right, bottom in boxes:
            mask = np.zeros((image.height, image.width), bool)
            if not missing or top < 35:
                mask[round(top):round(bottom), round(left):round(right)] = True
            yield mask

    modules = []

    def worker(python, module, job, device, cwd=None):
        modules.append((module, device))
        serialized = json.dumps(job, default=str)
        assert "secret_" not in serialized
        assert (edit in serialized) == (module == "mspr.perception")
        out = job["out"]
        if module == "mspr.perception":
            perception._ground(job)
        elif module == "video_edit.tracking":
            tracks = tracking.track(job["frames"], job["inventory"], out, segment)
            runtime.write_json(out / "tracks.json", tracks)
        else:
            assert module == "video_edit.assets" and cwd == args.sam3d_repo
            assert job["width"] == 160 and job["source"] == out
            plan = read(out / "scene_plan.json")
            assert plan["contact_chain"] == []
            assert [o["id"] for o in plan["objects"]] == ["dot", "ledge"]
            assert all(o["shape"] == "mesh" and not o["resting_on"] for o in plan["objects"])
            (out / "assets").mkdir()
            for obj in plan["objects"]:
                path = out / "assets" / (obj["id"] + ".npz")
                path.write_bytes(b"asset")
                obj["asset"] = str(path)
            camera = dict(background=str(out / "background.png"))
            (out / "background.png").write_bytes(b"background")
            runtime.write_json(out / "camera.json", camera)
            runtime.write_json(out / "scene_assets.json", dict(camera, objects=plan["objects"]))

    monkeypatch.setattr(perception.vlm_worker, "load_local", lambda model: None)
    monkeypatch.setattr(planning, "_generate", generate)
    monkeypatch.setattr(perception.sam3d_backend, "installation", lambda *a: a)
    monkeypatch.setattr(runtime, "run_worker", worker)
    if missing:
        with pytest.raises(ValueError, match="no visible mask.*ledge"):
            perception.prepare(args, source)
        assert not (source / "scene_assets.json").exists()
        assert read(source / "attempts/ground/000.json")["selected"]
        assert read(source / "grounding.json")["instruction"] == edit
        assert len(modules) == 2
        return
    result = perception.prepare(args, source)
    assert modules == [("mspr.perception", "1,2"), ("video_edit.tracking", "3"),
                       ("video_edit.assets", "4")]
    assert result == read(source / "grounding.json")
    assert result["new_object"] and result["objects"][0]["roles"] == ["prototype"]
    assert (source / "masks/dot/00000.png").is_file() and (source / "tracks.mp4").is_file()
    assert read(source / "tracks.json")["tracks"][0]["bbox_px"] == [16, 18, 32, 36]
    assets = read(source / "scene_assets.json")
    assert all(Path(o["asset"]).is_file() for o in assets["objects"])
    assert Path(assets["background"]) == source / "background.png"
    assert read(source / "camera.json")["background"] == assets["background"]
    with pytest.raises(ValueError, match="empty source"):
        perception.prepare(args, source)
