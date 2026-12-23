import json
from unittest.mock import Mock

import numpy as np
from PIL import Image
import pytest

from code2image.video_edit import planning


BALL = dict(id="ball", appearance="striped ball", motion="still", keyframe=0,
            bbox_2d=[210, 410, 290, 550])
CUP = dict(id="cup", appearance="white cup", motion="enters from left", keyframe=50,
           bbox_2d=[45, 290, 225, 520])
REMOVE = "From frame 49 onwards, remove the striped ball."
INTENT = dict(candidate_ids=["ball"], mention="striped ball", time_text="From frame 49 onwards")


def _run(monkeypatch, tmp_path, responses, **options):
    processor, network = Mock(), Mock()
    processor.apply_chat_template.return_value.to.return_value = {"input_ids": np.zeros((1, 4))}
    network.generate.return_value = np.zeros((1, 11))
    processor.batch_decode.side_effect = [["```json\n" + json.dumps(reply) + "\n```"]
                                          for reply in responses]
    load = Mock(return_value=(processor, network, "cuda"))
    monkeypatch.setattr(planning.vlm_worker, "load_local", load)
    frames = []
    for i in range(96):
        path = tmp_path / f"secret_filename_{i}.png"
        Image.new("RGB", (32, 18), (i, 0, 0)).save(path)
        frames.append(str(path))
    planning.run(dict(model="/models/Qwen", seed=42, frames=frames, indices=[0, 48, 95],
                      out=str(tmp_path), **options))
    load.assert_called_once_with("/models/Qwen")
    assert network.generate.call_args.kwargs["do_sample"] is False
    return [req.args[0][1]["content"] for req in processor.apply_chat_template.call_args_list]


def _read(path):
    return json.loads(path.read_text())


def test_source_review_at_native_fps_then_isolated_intents(tmp_path, monkeypatch):
    add = "Add a third ball."
    requests = _run(monkeypatch, tmp_path, [
        dict(objects=[BALL], review_intervals=[[48, 50], [50, 51]]),
        dict(objects=[BALL, CUP]),
        INTENT,
        dict(candidate_ids=[], mention="a third ball", time_text="", new_object=True),
    ], instructions={"i0": REMOVE, "i1": add})
    source, review, first, second = requests
    assert "secret_filename" not in str(requests)
    assert REMOVE not in str([source, review, second])
    assert add not in str([source, review, first])
    assert "i=48, t=2.000 s" in source[2]["text"]
    assert [v["image"].getpixel((0, 0))[0] for v in review if v["type"] == "image"] == [48, 49, 50, 51]
    inv = _read(tmp_path / "inventory.json")
    assert inv == planning.normalize_inventory(inv)
    assert inv["observed_indices"] == [0, 48, 49, 50, 51, 95]
    assert [item["id"] for item in inv["objects"]] == ["ball", "cup"]
    assert inv["bbox_format"] == "xyxy" and inv["bbox_range"] == [0, 1000]
    assert _read(tmp_path / "i0.json")["time_text"] == "From frame 49 onwards"
    assert _read(tmp_path / "i1.json")["new_object"] is True
    attempt = _read(tmp_path / "attempts" / "observe" / "001.json")
    assert attempt["indices"] == [48, 49, 50, 51] and attempt["selected"]
    assert attempt["model"] == "Qwen" and attempt["usage"]["output_tokens"] == 7


def test_supplemental_request_keeps_previous_ids_and_boxes(tmp_path, monkeypatch):
    new = dict(BALL, keyframe=52, bbox_2d=[300, 420, 380, 560])
    request, = _run(monkeypatch, tmp_path, [dict(objects=[new, CUP])],
                    inventory=dict(objects=[BALL], observed_indices=[0, 95]), instructions={},
                    review=dict(frames=[50, 51, 52], objects=["possible cup"]))
    assert "possible cup" in request[-1]["text"]
    result = _read(tmp_path / "inventory.json")
    assert result["observed_indices"] == [0, 50, 51, 52, 95]
    assert result["objects"][0]["observations"] == [dict(frame_index=0, bbox_2d=BALL["bbox_2d"])]


def test_repair_unseen_frame_and_isolate_bad_intent(tmp_path, monkeypatch):
    bad = dict(INTENT, candidate_ids=["not_visually_identified"])
    calls = _run(monkeypatch, tmp_path, [dict(objects=[CUP]), dict(objects=[BALL]), bad, bad, INTENT],
                 instructions={"i0": REMOVE, "i1": REMOVE})
    assert "unseen i=50" in calls[1][-1]["text"]
    assert not _read(tmp_path / "attempts" / "observe" / "000.json")["selected"]
    assert "candidate_ids" in _read(tmp_path / "i0.error.json")["error"]
    assert _read(tmp_path / "i1.json")["candidate_ids"] == ["ball"]


@pytest.mark.parametrize("changed", [
    dict(id="a__b"), dict(id="../mask"), dict(id="A" * 49), dict(keyframe=True), dict(keyframe=96),
    dict(bbox_2d=[20, 12, 10, 30]), dict(bbox_2d=[0, 10, 1001, 20]), dict(mass=1.5),
    dict(observations=[dict(frame_index=0, bbox_2d=[100, 100, 200, 200])]),
])
def test_invalid_observations(changed):
    with pytest.raises(ValueError):
        planning.normalize_inventory(dict(objects=[dict(BALL, **changed)]))


def test_duplicate_id_and_out_of_bounds_interval():
    with pytest.raises(ValueError, match="duplicate"):
        planning.normalize_inventory(dict(objects=[BALL, BALL]))
    with pytest.raises(ValueError, match="frame index"):
        planning.normalize_inventory(dict(objects=[BALL], review_intervals=[[0, 96]]))


@pytest.mark.parametrize("changed", [
    dict(mention="the football"), dict(time_text="2s"), dict(time_text=""),
    dict(candidate_ids=["ball", "ball"]), dict(candidate_ids=[]), dict(new_object=True),
    dict(instruction="altered"), dict(mass=1),
])
def test_invalid_intent(changed):
    with pytest.raises(ValueError):
        planning.normalize_intent(dict(INTENT, **changed), dict(objects=[BALL]), REMOVE)


def test_source_only_entry_review_and_first_seen(tmp_path, monkeypatch):
    arriving = dict(CUP, first_seen=49)
    requests = _run(monkeypatch, tmp_path, [
        dict(objects=[BALL]), dict(objects=[dict(arriving, keyframe=55)]),
        dict(links=[dict(id=None, appearance="white cup", motion="late entrant")]),
        dict(appearance="cup with broad white lid"),
    ], instructions={}, entry_index=49)
    assert len(requests) == 4
    assert "border" in requests[2][-1]["text"]
    assert "i=49," in str(requests[2])
    assert _read(tmp_path / "inventory.json")["objects"][1]["first_seen"] == 49
    with pytest.raises(ValueError, match="first_seen"):
        planning.normalize_inventory(dict(objects=[dict(arriving, first_seen=51)]))


def test_border_evidence_is_discriminative_or_abstains(tmp_path):
    frames = []
    for i in range(4):
        path = tmp_path / f"{i}.png"
        image = Image.new("RGB", (160, 90), "black")
        if i == 2:
            image.paste("red", (40, 0, 60, 9))
        if i == 3:
            image.paste("red", (40, 20, 60, 40))
            image.paste("green", (85, 20, 105, 40))
        image.save(path)
        frames.append(path)
    boxes = [[500, 200, 700, 500], [225, 200, 400, 500]]
    assert planning._entry_hint(frames, 2, 3, boxes) == 1
    assert planning._entry_hint(frames, 2, 3, [boxes[1], boxes[1]]) is None
    assert planning._entry_hint(frames, 1, 3, boxes) is None


def test_independent_detection_and_border_color_disambiguate_entry(tmp_path, monkeypatch):
    # The model initially assigns the old ID to the incoming instance.
    monkeypatch.setattr(planning, "_entry_hint", lambda *args: 0)
    candidates = [dict(CUP, keyframe=55), dict(BALL, keyframe=55)]
    _run(monkeypatch, tmp_path, [
        dict(objects=[BALL]), dict(objects=candidates),
        dict(links=[dict(id="ref0", appearance="striped", motion="moving"),
                    dict(id=None, appearance="striped", motion="moving")]),
        dict(appearance="smooth object with a white lid")
    ], instructions={}, entry_index=49)
    old, new = _read(tmp_path / "inventory.json")["objects"]
    assert old["id"] == "ball" and old["bbox_2d"] == BALL["bbox_2d"]
    assert new["first_seen"] == 49 and new["bbox_2d"] == CUP["bbox_2d"]
    assert new["appearance"] == "smooth object with a white lid"
    assert "uncertain" in new["motion"]
