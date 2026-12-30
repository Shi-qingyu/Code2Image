"""Exercise motion editing on small generated observations without models or a dataset."""

from io import BytesIO
import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from PIL import Image
import pytest

from code2image import gpt
from code2image.video_edit import motion
from code2image.video_edit.motion import execution, phycove
from code2image.video_edit.motion.agent import _preview_indices
from code2image.video_edit.motion.phycove import _measure


@pytest.fixture
def objects():
    return dict(video=dict(num_frames=8, width=64, height=32, fps=24), objects=[
        dict(id=0, category="ball", representation="center_radius", track_id="red_ball"),
        dict(id=1, category="wall", representation="bbox", editable=False),
    ])


EDIT = """from motion_api import *
target = load_motion()
target["ball"][:, 0] += 4
save_motion(target)
"""


def test_cached_tracks_to_trusted_program(tmp_path, objects):
    tracks = tmp_path / "tracks.json"
    rows = []
    for i in range(8):
        rows.append(dict(id="red_ball", frame_index=i, status="visible", bbox_px=[i, 6, i+8, 14]))
        rows.append(dict(id="wall", frame_index=i, status="visible", bbox_px=[50, 0, 55, 32]))
    rows[4].update(status="occluded", bbox_px=None)
    tracks.write_text(json.dumps(dict(tracks=rows)))
    program = tmp_path / "shift.py"
    program.write_text(EDIT)
    out = tmp_path / "run"
    target = motion.run(None, "Shift the ball right.", objects, out, tracking=dict(tracks=tracks),
                        program=program, trust_program=True, control=None)
    before = motion.load_motion(out / "source_motion.npz")
    after = motion.load_motion(out / "target_motion.npz")
    assert before.keys() == after.keys() == target.keys() == {"ball", "wall"}
    assert before["ball"].shape == (8, 3)
    assert before["wall"].shape == (8, 4)
    for key in before:
        np.testing.assert_array_equal(after[key], target[key], strict=True)
        assert after[key].dtype == before[key].dtype == np.float32
    np.testing.assert_array_equal(before["ball"][0], [4, 10, 4])
    assert np.isnan(before["ball"][2]).all()
    np.testing.assert_array_equal(after["ball"], before["ball"] + [4, 0, 0])
    np.testing.assert_array_equal(after["wall"], before["wall"])
    assert set(json.loads((out / "report.json").read_text())["changed"]) == {"ball"}
    assert (out / "edit.py").read_text() == EDIT


def test_query_edit_preview_and_accept(tmp_path, objects, monkeypatch):
    frames = tmp_path / "frames"
    frames.mkdir()
    for i in range(8):
        Image.new("RGB", (64, 32), (i, 0, 0)).save(frames / f"{i}.png")
    source = dict(ball=np.tile([8., 10., 4.], (8, 1)), wall=np.tile([50., 0., 55., 32.], (8, 1)))
    out = tmp_path / "result"

    def execute(root, program, arrays, *, trusted, **kwargs):
        assert not trusted
        assert program.read_text() == EDIT
        return dict(arrays, ball=arrays["ball"] + [4, 0, 0])

    monkeypatch.setattr(execution, "execute", execute)

    def complete(instructions, prompt, *, image):
        state = json.loads(prompt)
        assert image[0] == out / "source.jpg"
        assert all(path.is_file() for path in image)
        if state["turns_left"] == 3:
            assert state["candidate"] is None
            return '{"action":"query","keys":["ball"],"frames":[0,2]}', {}
        if state["turns_left"] == 2:
            assert state["queries"][0]["source"]["ball"] == [[8, 10, 4], [8, 10, 4]]
            assert image[1].name == "query.png"
            return json.dumps(dict(action="edit", code=EDIT, frames=[0, 2])), {}
        assert state["candidate"]["preview_indices"] == [0, 2]
        assert state["candidate"]["changed"]["ball"]["count"] == 8
        with Image.open(image[1]) as preview:
            assert preview.format == "PNG"
        assert not (out / "target_motion.npz").exists()
        return '{"action":"accept","reason":"Ball shifted by four pixels."}', {}

    target = motion.run(frames, "Shift the ball right.", objects, out, source_motion=source,
                        complete=complete, max_turns=3, control=None)
    assert json.loads((out / "acceptance.json").read_text())["program_turn"] == 2
    np.testing.assert_array_equal(target["ball"], source["ball"] + [4, 0, 0])
    np.testing.assert_array_equal(target["wall"], source["wall"])


@pytest.mark.parametrize("mutation,message", [
    ('target["wall"][:, 0] += 1', "locked"),
    ('target["ball"] = target["ball"][:-1]', "preserve"),
])
def test_invalid_edits_never_published(tmp_path, objects, mutation, message):
    program = tmp_path / "bad.py"
    program.write_text(EDIT.replace('target["ball"][:, 0] += 4', mutation))
    out = tmp_path / "run"
    source = dict(ball=np.tile([8., 10., 4.], (8, 1)), wall=np.tile([50., 0., 55., 32.], (8, 1)))
    with pytest.raises(ValueError, match=message):
        motion.run(None, "Move ball.", objects, out, source_motion=source,
                   program=program, trust_program=True, control=None)
    assert not (out / "target_motion.npz").exists()


@pytest.mark.parametrize("api", ["chat", "responses"])
def test_gpt_preserves_image_order(tmp_path, monkeypatch, api):
    images = [tmp_path / "source.jpg", tmp_path / "preview.png"]
    images[0].write_bytes(b"abc")
    images[1].write_bytes(b"def")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    def respond(req, *, timeout):
        body = json.loads(req.data)
        if api == "chat":
            parts = body["messages"][-1]["content"]
            urls = [part["image_url"]["url"] for part in parts[1:]]
            reply = dict(choices=[dict(message=dict(content="ok"))])
        else:
            parts = body["input"][0]["content"]
            urls = [part["image_url"] for part in parts[1:]]
            reply = dict(output=[dict(type="message", role="assistant",
                                      content=[dict(type="output_text", text="ok")])])
        assert parts[0]["text"] == "review"
        assert urls == ["data:image/jpeg;base64,YWJj", "data:image/png;base64,ZGVm"]
        return BytesIO(json.dumps(reply).encode())

    monkeypatch.setattr(gpt, "build_opener", lambda *args: SimpleNamespace(open=respond))
    client = gpt.Client(api=api, base_url="https://example.org/v1")
    assert client.complete("system", "review", image=images)[0] == "ok"


def test_preview_keeps_first_contact():
    report = dict(changed={"block": dict(first=1, last=52, peak_step_px={"frame": 2},
                                         peak_acceleration_px={"frame": 9},
                                         peak_velocity_change_px={"frame": 10})},
                  overlaps=[dict(entered=[8], exited=[10])])
    indices = _preview_indices(report, 96)
    assert {0, 8, 10, 95} <= set(indices)
    assert len(indices) <= 16


def test_phycove_rejects_wrong_speed(tmp_path):
    case = SimpleNamespace(name="picnic_ground_blanket/edit_faster")
    info = dict(video=dict(num_frames=8, width=64, height=32, fps=24),
                objects=[dict(key="orange_a", representation="center_radius")])
    (tmp_path / "objects.json").write_text(json.dumps(info))
    track = np.column_stack((np.arange(8.), np.full(8, 8.), np.full(8, 2.)))
    np.savez(tmp_path / "source_motion.npz", orange_a=track)
    np.savez(tmp_path / "target_motion.npz", orange_a=track + [1, 0, 0])
    with pytest.raises(ValueError, match="ratio"):
        _measure(case, tmp_path, None)
    np.savez(tmp_path / "target_motion.npz", orange_a=track * [2, 1, 1])
    assert _measure(case, tmp_path, None)["measured_ratio"] == 2


@pytest.mark.parametrize("mode", ["replay", "interactive", "agent"])
def test_phycove_trusts_only_bundled_replays(tmp_path, monkeypatch, mode):
    case = phycove.dataset.Case("picnic_ground_blanket", "edit_faster", tmp_path / "source.mp4", "Roll faster")
    monkeypatch.setattr(phycove.dataset, "select", lambda *_: ([case], {}))
    monkeypatch.setattr(phycove, "_source", lambda *_: ({}, tmp_path / "tracks.json"))
    monkeypatch.setattr(phycove, "_measure", lambda *_: {"changed": ["orange_a"]})
    monkeypatch.setattr(gpt, "Client", Mock())
    run = Mock()
    monkeypatch.setattr(phycove, "run", run)
    args = ["--out", str(tmp_path / "result")]
    if mode != "replay":
        args.extend(["--mode", mode])
    assert phycove.main(args) == 0
    run.assert_called_once()
    options = run.call_args.kwargs
    assert options.get("trust_program", False) is (mode == "replay")
    expected = phycove.EXAMPLES / "picnic_ground_blanket.py" if mode == "replay" else None
    assert options.get("program") == expected


def test_replay_rejects_non_bundled_case():
    with pytest.raises(SystemExit) as exc:
        phycove.options(["--case", "other_scene/other_edit"])
    assert exc.value.code == 2


def test_untrusted_worker_isolated_without_proc_mount(tmp_path, monkeypatch):
    monkeypatch.setattr(execution.shutil, "which", lambda _: "/usr/bin/bwrap")
    cmd = execution._command(tmp_path, tmp_path / "edit.py", None, 30, trusted=False)
    assert cmd[0] == "/usr/bin/bwrap"
    assert "--unshare-all" in cmd
    assert "--proc" not in cmd
    assert "/proc" not in cmd or cmd[cmd.index("/proc") - 1] == "--dir"
