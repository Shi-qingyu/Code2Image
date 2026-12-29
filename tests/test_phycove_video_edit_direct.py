"""Exercise direct edits with real scheduler, image evidence and MP4 handoff."""

from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest

from test_phycove_video_edit_pipeline import pilot
from code2image import runtime
from code2image.video import video_writer
from code2image.video_edit import direct, downstream, editor, gpt_tasks, refine
from code2image.video_edit.__main__ import options
from code2image.video_edit.cache import read
from code2image.video_edit.patch import apply_patch


def prior():
    K = [[15, 0, 16], [0, 15, 9], [0, 0, 1]]
    return dict(width=32, height=18, fps=24, frames=96, camera_position=[0]*3,
                K=K, source_K=K, view=np.eye(4).tolist(), objects=[
                    dict(id="ball", shape="sphere", asset="/classified/ball.npz", size=[2]*3,
                         keyframe=45, position=[0, 0, 10], rotation=np.eye(3).tolist(), dynamic=True),
                    dict(id="floor", shape="plane", size=[20, 20, .1], position=[0, 0, 9],
                         dynamic=False, rotation=np.eye(3).tolist())])


def state():
    return dict(bodies=dict(
        floor=dict(fixed=True, material="rigid", friction=.3, restitution=.2),
        ball=dict(fixed=False, material="rigid", velocity=[1, 0, 0], angular_velocity=[0, 1, 0],
                  mass=.5, friction=.2, restitution=.6, position=[.1, 0, 10], rotation_deg=[0, 0, 90])),
        assumptions=["Assume constant scale."])


@pytest.mark.parametrize("invalid", [dict(position=[float("nan"), 0, 0]), dict(friction=-1),
                                     dict(asset="untrusted"), dict(fixed="false"), dict(material="gas"),
                                     dict(velocity=[0]), dict(rotation_deg=[0, True, 0])])
def test_source_boundary(invalid):
    raw = state()
    raw["bodies"]["ball"].update(invalid)
    with pytest.raises(ValueError):
        direct.decode(raw, prior())


def test_container_follows_corrected_initial_pose():
    initial, raw = prior(), state()
    initial["objects"][0].update(shape="mesh", hollow=True)
    initial["objects"].insert(0, dict(id="water", shape="mesh", position=[.2, 0, 10],
                                     fill={"container": "ball"}))
    raw["bodies"]["water"] = dict(fixed=False, material="liquid", density=1000, young=15000,
                                  poisson=.25, kinematic_viscosity=1e-6,
                                  velocity=[1, 0, 0], angular_velocity=[0, 1, 0])
    before = deepcopy(initial)
    scene, program = direct.decode(raw, initial)
    assert before == initial
    np.testing.assert_allclose(scene["objects"][0]["position"], [.1, .2, 10])
    np.testing.assert_allclose(scene["objects"][0]["rotation"], scene["objects"][1]["rotation"])
    assert program["bodies"]["water"]["solver"] == "mpm"
    with pytest.raises(ValueError, match="positive poisson"):
        apply_patch(scene, program, dict(schema_version=1, edits=[
            dict(op="set", property="poisson", value=0., object_id="water", frame_index=0)]))
    with pytest.raises(ValueError, match="positive poisson"):
        direct.decode(dict(raw, bodies=dict(raw["bodies"], water=dict(raw["bodies"]["water"], poisson=0))),
                      initial)
    with pytest.raises(ValueError):
        direct.decode(dict(raw, events=[]), initial)
    del raw["bodies"]["floor"]
    with pytest.raises(ValueError, match="IDs"):
        direct.decode(raw, initial)


def test_direct_workflow_options():
    a = options(["run", "--workflow", "direct", "--devices", "0,1"])
    assert a.out.name == "direct" and a.stop_after == "refine" and a.noise_mode == "global"
    for extra in (["--with-reviews"], ["--stop-after", "fit"], ["--start-at", "replay"]):
        with pytest.raises(SystemExit):
            options(["run", "--workflow", "direct", *extra])


def test_one_source_two_isolated_edits(pilot, monkeypatch):
    p = pilot
    p.cmd.extend(["--workflow", "direct", "--devices", "0,1"])
    assert p.cli("--stop-after", "scene") == 0
    assert p.calls == ["prepare", "observe", "track"]
    assert len(p.requests) == 1
    workers, calls, handoff = [], [], []

    class GPT:
        def complete(self, instructions, prompt, *, image):
            assert image.is_file()
            assert all(token not in prompt for token in ("classified", "hidden_", "secret_", "forbidden"))
            data = json.loads(prompt)
            calls.append(instructions)
            if instructions == direct.AUTHOR:
                assert "edit 1" not in prompt and "edit 2" not in prompt
                assert {0, 1, 2, 45, 95} <= set(data["indices"])
                assert "early_velocity" in data["motion"]["ball"]
                return json.dumps(state()), {}
            assert instructions == editor.AUTHOR
            resize = "edit 1" in data["intent"]["instruction"]
            prop = "size" if resize else "mass"
            change = dict(op="scale", object_id="ball", frame_index=0, property=prop, factor=2)
            return json.dumps(dict(patch=dict(schema_version=1, edits=[change]),
                checks=dict(schema_version=1, prefix_frames=0, inspect_pairs=[],
                            allowed_fields=["ball." + prop]))), {}

    def worker(python, module, job, device, **kwargs):
        out = Path(job["out"])
        workers.append(module)
        if module == "video_edit.assets":
            (out / "assets").mkdir()
            for name in ("assets/ball.npz", "background.png", "background_mask.png"):
                (out / name).write_bytes(b"mock asset")
            runtime.write_json(out / "scene_assets.json", prior())
            runtime.write_json(out / "camera.json", {})
            return
        assert module in ("genesis_sim", "genesis_render")
        obj = job["scene"]["objects"][0]
        body = job["program"]["bodies"]["ball"]
        assert obj["position"] == [.1, 0, 10] and body["velocity"] == [1, 0, 0]
        np.testing.assert_allclose(np.array(obj["rotation"]) @ [1, 0, 0], [0, 1, 0], atol=1e-7)
        if "hidden_1" in str(out):
            assert obj["size"] == [4]*3 and body["mass"] == .5
            assert obj["asset_scale"] == [2]*3
        else:
            assert obj["size"] == [2]*3 and body["mass"] == 1
            assert "asset_scale" not in obj
        if module == "genesis_sim":
            (out / "motion").mkdir()
            for i in range(96):
                np.savez(out / f"motion/{i:05d}.npz", ball__pos=obj["position"], ball__rot=obj["rotation"],
                         floor__pos=[0, 0, 9], floor__rot=np.eye(3))
            runtime.write_json(out / "events.json", dict(interventions=[]))
        else:
            assert job["controls"] is False and (job["motion"] / "00095.npz").exists()
            with video_writer(out / "reference.mp4", 32, 18, 24) as emit:
                for _ in range(96):
                    emit(np.full((18, 32, 3), int(100*body["mass"]), np.uint8))

    def h3(args, cases):
        for case in cases:
            draft = p.root / "drafts" / (case.name + ".mp4")
            assert draft.read_bytes() == (p.root / "cases" / case.name / "draft.mp4").read_bytes()
            handoff.append((case.name, args.noise_strength))

    monkeypatch.setattr(gpt_tasks, "make_client", lambda args: GPT())
    monkeypatch.setattr(downstream.sam3d_backend, "installation", lambda *args: args)
    monkeypatch.setattr(runtime, "run_worker", worker)
    monkeypatch.setattr(refine, "run", h3)
    assert p.cli("--stop-after", "keyframes") == 0
    assert not calls
    assert p.cli("--start-at", "program") == 0
    assert calls == [direct.AUTHOR, editor.AUTHOR, editor.AUTHOR]
    assert workers == ["video_edit.assets"] + ["genesis_sim", "genesis_render"] * 2
    assert not any((p.src / name).exists() for name in ("poses.npz", "fit.json", "replay"))
    assert read(p.src / "initial/state.json") == state()
    assert len(handoff) == 2
    assert p.cli("--noise-strength", ".75") == 0
    assert len(workers) == 5 and len(calls) == 3 and handoff[-1][1] == .75
    p.manifest["edits"][0]["prompts"]["quantitative"]["en"] = "edit 1 again"
    runtime.write_json(p.mpath, p.manifest)
    assert p.cli() == 0
    assert len(workers) == 7 and calls[3:] == [editor.AUTHOR]
    assert (p.root / "cases/secret_scene/hidden_2/draft.mp4").is_file()


def test_standalone_without_benchmark(tmp_path, monkeypatch):
    from code2image.video_edit import dataset
    from code2image.video_edit.__main__ import run
    source = tmp_path / "local.mp4"
    source.write_bytes(b"source")
    flags = ["run", "--workflow", "direct", "--source-video", str(source),
             "--out", str(tmp_path / "out"), "--devices", "0,1", "--start-at", "refine",
             "--data", str(tmp_path / "missing"), "--instruction", "Double the velocity.",
             "--instruction", "Delete the ball."]
    args = options(flags)
    cases = dataset.custom(source, args.instruction)
    assert cases == dataset.custom(source, args.instruction[::-1])[::-1]
    assert args.split == "custom" and cases[0].scene == cases[1].scene
    root = args.out / "predicted/custom"
    for case in cases:
        draft = root / "drafts" / (case.name + ".mp4")
        draft.parent.mkdir(parents=True, exist_ok=True)
        draft.write_bytes(b"draft")

    def generate(args, root, pending):
        for stage, item in pending:
            assert item["source"] == str(source)
            with stage.publish() as work:
                for name in stage.outputs:
                    (work / name).write_bytes(b"generated")

    panels = []
    monkeypatch.setattr(refine.phycove_media, "check_clip", lambda path: None)
    monkeypatch.setattr(refine, "_generate_from_drafts", generate)
    monkeypatch.setattr(refine.phycove_media, "compare", lambda clips, dest: panels.append(clips))
    assert run(args) == 0
    assert len(panels) == 2
    for case, group in zip(cases, panels):
        assert group == [("Source", source), ("Draft", root / "drafts" / (case.name + ".mp4")),
                         ("Output", root / "cases" / case.name / "output.mp4")]
    with pytest.raises(SystemExit):
        options(flags + ["--case", "some/benchmark"])
