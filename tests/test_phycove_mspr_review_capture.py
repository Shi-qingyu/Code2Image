"""Model I/O recording at the live boundaries, using small CPU fixtures."""

import hashlib
import json
from types import SimpleNamespace

from PIL import Image
import pytest

from code2image.mspr import perception
from code2image.mspr.planner import Planner, SYSTEM
from code2image.mspr.review import capture, worker
from code2image.mspr.review.__main__ import export
from code2image.runtime import write_json
from code2image.video_edit.cache import read, signature


@pytest.mark.parametrize("valid", [True, False])
def test_qwen_exact_images_and_response_survive_rejection(tmp_path, monkeypatch, valid):
    root = tmp_path / "model_io"
    image = Image.new("RGB", (32, 18), (30, 50, 100))
    item = dict(id="a", motion="still", appearance="blue disk", roles=["target"],
                bbox_2d=[200, 100, 500, 800], keyframe=0)
    text = "Answer\n```json\n" + json.dumps(dict(new_object=False, ambiguity="", objects=[item])) + "\n```"
    if not valid:
        text = "invalid answer"
    processor = SimpleNamespace(apply_chat_template=lambda messages, **kwargs: "forwarded")
    monkeypatch.setattr(perception.vlm_worker, "load_local", lambda _: (processor, None, None))

    def generate(loaded, system, prompt, frames, indices):
        content = [dict(type="text", text="time"), dict(type="image", image=image),
                   dict(type="text", text=prompt)]
        assert loaded[0].apply_chat_template([dict(content=content)]) == "forwarded"
        return text, {"output_tokens": 7}

    monkeypatch.setattr(perception.planning, "_generate", generate)
    job = dict(out=tmp_path, model_io=root, indices=[0], frames=[], model="Qwen", seed=42, instruction="指令")
    slot = root / "01_qwen/calls/0000"
    if valid:
        perception._ground(job)
        assert (slot / "output/boxes_00000.png").is_file()
    else:
        with pytest.raises(ValueError):
            perception._ground(job)
    assert read(slot / "status.json")["status"] == ("ok" if valid else "error")
    assert read(slot / "input/prompt.json")["instruction"] == "指令"
    assert (slot / "input/system.txt").read_text() == perception.GROUND
    assert (slot / "output/response.txt").read_text() == text
    assert read(slot / "output/receipt.json")["selected"] is valid
    with Image.open(slot / "input/frame_00000.png") as saved:
        assert saved.tobytes() == image.tobytes()


def test_gpt_records_each_actual_turn_before_parsing_and_keeps_images(tmp_path):
    root = tmp_path / "model_io"
    geometry = SimpleNamespace(out=tmp_path, source=tmp_path, objects={},
                               call=lambda *a, **kw: {"estimate": 12})
    texts = iter(['{"tools":[{"name":"inspect_asset","object_id":"x"}]}', "malformed", '{"objects":[]}'])
    client = SimpleNamespace(complete=lambda *a, **kw: (next(texts), {"usage": {}, "api_key": "secret"}))
    planner = Planner(client, geometry, dict(frames=96, fps=24), {}, "edit", model_io=root)
    planner.image = tmp_path / "source.jpg"
    planner.image.write_bytes(b"original")
    with pytest.raises(json.JSONDecodeError):
        planner.propose(None)
    assert planner.propose(dict(round=0, issues=[])) == {"objects": []}
    planner.image.write_bytes(b"changed")
    calls = root / "04_gpt/calls"
    assert (calls / "0000/input/image.jpg").read_bytes() == b"original"
    assert not (calls / "0001/input/image.jpg").exists()
    assert read(calls / "0000/input/prompt.json")["tool_history"] == []
    assert len(read(calls / "0001/input/prompt.json")["tool_history"]) == 1
    assert (calls / "0001/output/response.txt").read_text() == "malformed"
    assert not (calls / "0001/output/response.json").exists()
    assert read(calls / "0002/input/prompt.json")["previous_attempt"]["round"] == 0
    for i, call in enumerate(planner.calls):
        folder = calls / f"{i:04d}"
        assert (folder / "input/system.txt").read_text() == SYSTEM
        assert signature(read(folder / "input/prompt.json")) == call["request"]
        assert signature((folder / "output/response.txt").read_text()) == call["response"]
        assert "secret" not in (folder / "output/metadata.json").read_text()


def test_failed_gpt_request_saves_input_without_transport_error_text(tmp_path):
    def fail(*args, **kwargs):
        raise RuntimeError("secret transport detail")

    with pytest.raises(RuntimeError):
        capture.complete(SimpleNamespace(complete=fail), "system", "{}", None, tmp_path, 0, 0)
    slot = tmp_path / "04_gpt/calls/0000"
    assert read(slot / "input/prompt.json") == {}
    assert read(slot / "status.json") == dict(status="error", round=0, error_type="RuntimeError")
    assert not (slot / "output/response.txt").exists()


def test_sam3d_call_order_matches_registration_with_shared_keyframe(tmp_path):
    rows = [dict(id=k, asset="obj.npz", keyframe=i) for k, i in (("x", 9), ("y", 4), ("z", 4))]
    calls = tmp_path / "calls"
    for i, op in enumerate(("compute_pointmap", "compute_pointmap", "reconstruct", "reconstruct",
                            "compute_pointmap", "reconstruct")):
        slot = calls / f"{i:04d}"
        (slot / "input").mkdir(parents=True)
        write_json(slot / "status.json", dict(operation=op))
        write_json(slot / "input/request.json", dict(seed=42))
    worker._associate_calls(tmp_path, dict(objects=rows))
    data = [read(s / "input/request.json") for s in sorted(calls.iterdir())]
    assert [d["frame_index"] for d in data] == [0, 4, 4, 4, 9, 9]
    assert [d["object_id"] for d in data] == [None, None, "y", "z", None, "x"]


def test_older_failure_export_is_separate_and_does_not_manufacture_outputs(tmp_path):
    run = tmp_path / "old"
    key = "simulation/s/e"
    folder = run / "cases" / key / "source/attempts/ground"
    folder.mkdir(parents=True)
    prompt = json.dumps(dict(instruction="remove", allowed_indices=[0]))
    write_json(run / "protocol.json", dict(inputs=[dict(id=key, instruction="remove")]))
    write_json(folder / "000.json", dict(output="bad answer", selected=False, indices=[0],
               input_sha256=hashlib.sha256((perception.GROUND + prompt).encode()).hexdigest()))
    output = tmp_path / "partial"
    assert export(run, output) == output / "index.html"
    root = output / "cases" / key / "model_io"
    assert (root / "01_qwen/calls/0000/output/response.txt").read_text() == "bad answer"
    assert read(root / "04_gpt/evidence.json")["status"] == "missing"
    assert not (run / "cases" / key / "model_io").exists()
    with pytest.raises(ValueError):
        export(run, run / "unsafe")
