"""Reconstruct old GPT records from synthetic receipts, without model or tool calls."""

import json

from code2image.mspr import planner
from code2image.mspr.review.history import recover_gpt
from code2image.runtime import write_json
from code2image.video_edit.cache import digest, read, signature


def _case(tmp_path):
    case = tmp_path / "cases/simulation/scene/edit"
    source = case / "source"
    (source / "frames").mkdir(parents=True)
    # These files deliberately cannot be used to regenerate an input montage.
    (source / "frames/00000.png").write_bytes(b"not a PNG")
    write_json(source / "tracks.json", {})
    (case / "source.jpg").write_bytes(b"original montage")
    write_json(tmp_path / "protocol.json",
               dict(gpt_prompt=signature(planner.SYSTEM), settings=dict(gpt_model="test", gpt_api="responses")))
    write_json(source / "grounding.json", dict(instruction="edit", objects=[]))
    write_json(source / "scene_assets.json", dict(frames=96, fps=24, objects=[
        dict(id="body", position=[0, 1, 2], asset="asset.npz", glb="/private/asset.glb"),
        dict(id="floor", asset=None),
    ]))
    context = dict(edit="edit", source_observations=dict(instruction="edit", objects=[]),
                   assets=[dict(object_id="body", visual_asset="asset.glb",
                                position_m=[0, 1, 2], bounds_size_m=None)],
                   frames=96, fps=24, tools=planner.TOOLS, scale_prior=None,
                   world_to_camera=None, intrinsics=None, image_size=[None, None])
    return case, context


def test_reconstructs_tool_boundaries_feedback_and_images(tmp_path, monkeypatch):
    case, context = _case(tmp_path)
    root = tmp_path / "review/model_io"
    (case / "views_000.png").write_bytes(b"views")
    tools = [dict(query=dict(name=name, object_id="body"), result=result) for name, result in [
        ("inspect_asset", {"samples": 3}),
        ("render_multiview", {"image": "views_000.png"}),
        ("estimate_dimensions", {"size_m": [1, 2, 3]}),
    ]]
    write_json(case / "tools.json", tools)
    first = dict(round=0, proposal={"objects": []}, executable=False, issues=[{"detail": "empty"}])
    last = dict(round=1, proposal={"object_id": "body"}, executable=True, issues=[])
    calls = []
    for turn, (kind, end, image, answer) in enumerate([
        ("tools", 0, "source.jpg", {"tools": [r["query"] for r in tools[:2]]}),
        ("tools", 2, "views_000.png", {"tools": [tools[2]["query"]]}),
        ("candidate", 3, None, first["proposal"]),
        ("candidate", 3, "source.jpg", last["proposal"]),
    ]):
        req = dict(context, previous_attempt=first if turn == 3 else None,
                   tool_history=tools[:end], remaining_tool_turns=max(0, 2 - turn))
        calls.append(dict(kind=kind, round=int(turn == 3), image=image, request=signature(req),
                          response=signature(json.dumps(answer, separators=(",", ":"))), model="test"))
    write_json(case / "trace.json", dict(gpt_calls=calls, attempts=[first, last]))
    receipt = tmp_path / "records/simulation/scene/edit"
    receipt.mkdir(parents=True)
    write_json(receipt / "result.json", dict(hashes={"source.jpg": digest(case / "source.jpg")}))
    before = {f: digest(f) for f in case.rglob("*") if f.is_file()}
    monkeypatch.setattr(planner.Planner, "propose", lambda *a: (_ for _ in ()).throw(AssertionError()))

    recover_gpt(case, root, "edit")
    assert {f: digest(f) for f in case.rglob("*") if f.is_file()} == before
    stage = root / "04_gpt"
    info = read(stage / "evidence.json")
    assert info["verified_requests"] == info["verified_responses"] == info["calls"] == 4
    assert info["status"] == "partial" and info["system_verified"] and info["missing"]
    slots = sorted((stage / "calls").iterdir())
    for slot, call in zip(slots, calls, strict=True):
        assert (slot / "input/system.txt").read_text() == planner.SYSTEM
        assert signature(read(slot / "input/prompt.json")) == call["request"]
        assert not (slot / "output/response.txt").exists()
    assert (slots[0] / "input/image.jpg").read_bytes() == b"original montage"
    assert (slots[1] / "input/image.png").read_bytes() == b"views"
    assert not list((slots[2] / "input").glob("image.*"))
    assert read(slots[0] / "output/tool_history.json") == tools[:2]
    assert read(slots[1] / "output/response.json") == {"tools": [tools[2]["query"]]}
    assert read(slots[3] / "input/prompt.json")["previous_attempt"] == first
    assert read(slots[3] / "output/response.json") == last["proposal"]


def test_unverifiable_prompt_and_reply_never_claim_raw_text(tmp_path):
    case, _ = _case(tmp_path)
    write_json(tmp_path / "protocol.json", dict(gpt_prompt=signature("different system")))
    write_json(case / "trace.json", dict(
        gpt_calls=[dict(kind="candidate", round=0, request="stale", response="different", image="../secret.jpg"),
                   dict(kind="request_error", round=1, image=None)],
        attempts=[dict(round=0, proposal={"objects": []}), dict(round=1, issues=["request failed"])]))
    root = tmp_path / "model_io"
    recover_gpt(case, root, "edit")
    first, failed = sorted((root / "04_gpt/calls").iterdir())
    status = read(first / "status.json")
    assert not status["request_verified"] and not status["response_verified"] and not status["system_verified"]
    assert not status["raw_response_available"] and status["missing"]
    assert not any((first / "input" / f).exists() for f in ("system.txt", "prompt.json", "image.jpg"))
    assert read(first / "output/response.json") == {"objects": []}
    assert read(failed / "status.json")["status"] == "error"
    assert not (failed / "output/response.json").exists()


def test_no_gpt_trace(tmp_path):
    root = tmp_path / "model_io"
    recover_gpt(tmp_path / "no_case", root, "edit")
    info = read(root / "04_gpt/evidence.json")
    assert info["status"] == "missing" and info["calls"] == 0 and info["missing"]
