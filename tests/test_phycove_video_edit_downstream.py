"""End-to-end scheduler test using toy rigid states and actual videos, without GPUs."""

import json
from pathlib import Path

import numpy as np
import pytest

from test_phycove_video_edit_pipeline import pilot
from code2image import runtime
from code2image.video import video_writer
from code2image.video_edit import downstream, editor, gpt_tasks, inverse, interventions
from code2image.video_edit.cache import read


@pytest.fixture
def rig(pilot, monkeypatch, request):
    p = pilot
    if getattr(request, "param", None) != "direct":
        p.cmd.append("--with-reviews")
    if isinstance(getattr(request, "param", None), int):
        p.cmd.extend(["--reviews", str(request.param)])
    assert p.cli() == 0
    p.decisions = []
    p.unauthorized = False
    p.solver_calls = []
    p.assets = 0
    p.ledger = []
    p.drafts = p.root / "drafts/secret_scene"
    p.output = p.root / "cases/secret_scene"
    scene = dict(width=32, height=18, fps=24, frames=96,
                 K=[[10, 0, 1], [0, 10, 1], [0, 0, 1]], view=np.eye(4).tolist(), objects=[
                     dict(id="ball", dynamic=True, shape="sphere", size=[2]*3, position=[0, 0, 10]),
                     dict(id="floor", dynamic=False, shape="plane", size=[20, 20, .1], position=[0, 0, 9])])

    def client(instructions, prompt, *, image):
        assert image.is_file()
        assert all(term not in prompt for term in ("hidden_", "secret_", "classified", "forbidden"))
        if instructions in (inverse.AUTHOR, inverse.REVIEW):
            assert "edit 1 ball" not in prompt and "edit 2 ball" not in prompt
        p.ledger.append(instructions)
        if instructions == inverse.AUTHOR:
            answer = dict(physics="body('ball',gs.materials.Rigid,mass=.2,velocity=[.01,0,0])\n"
                                  "body('floor',gs.materials.Rigid,fixed=True)",
                          fit_spec=dict(reference_mass_id="ball", assumptions=["known scale"], variables=[]))
        elif instructions == inverse.REVIEW:
            answer = dict(decision="accept", first_bad_frame=None, diagnosis="good")
        elif instructions == editor.AUTHOR:
            later = "edit 2 ball" in prompt
            change = (dict(op="remove", object_id="ball", frame_index=48) if later else
                      dict(op="scale", object_id="ball", property="initial_velocity", factor=1.2, frame_index=0))
            fields = ["ball.presence" if later else "ball.initial_velocity"]
            answer = dict(patch=dict(schema_version=1, edits=[change]),
                          checks=dict(schema_version=1, allowed_fields=fields,
                                      prefix_frames=change["frame_index"], inspect_pairs=[]))
        elif instructions == editor.REVIEW:
            answer = dict(passed=p.decisions.pop(0) if p.decisions else True,
                          source_model_error=False, feedback="reviewed")
        else:
            pytest.fail(instructions)
        return json.dumps(answer), {}

    def states(out, edits):
        (out / "motion").mkdir(parents=True)
        for i in range(96):
            present = not edits or i < edits[0]["frame_index"]
            np.savez(out / f"motion/{i:05d}.npz", ball__present=present,
                     ball__pos=[8 if p.unauthorized else 0, 0, 10], ball__rot=np.eye(3),
                     floor__pos=[0, 0, 9], floor__rot=np.eye(3))

    def worker(python, module, job, device, **kwargs):
        out = Path(job["out"])
        if module == "video_edit.assets":
            p.assets += 1
            (out / "assets").mkdir()
            for name in ("assets/ball.npz", "background.png", "background_mask.png"):
                (out / name).write_bytes(b"asset")
            runtime.write_json(out / "scene_assets.json", scene)
            runtime.write_json(out / "camera.json", {})
        elif module == "video_edit.pose":
            runtime.write_json(out / "scene.json", scene)
            runtime.write_json(out / "pose_metrics.json", {})
            np.savez(out / "poses.npz", ids=["ball", "floor"], positions=np.zeros((96, 2, 3)),
                     rotations=np.tile(np.eye(3), (96, 2, 1, 1)), observed=np.ones((96, 2), bool),
                     confidence=np.ones((96, 2)))
            states(out / "visual_replay", [])
        elif module == "genesis_sim":
            p.solver_calls.append(job["program"])
            interventions.schedule(job)
            states(out, job["interventions"])
            runtime.write_json(out / "events.json", dict(contacts=[], events=[], unfired=[],
                               masses_kg={"ball": .2}, interventions=job["interventions"]))
        elif module == "genesis_render":
            (out / "controls").mkdir(exist_ok=True)
            with video_writer(out / "reference.mp4", 32, 18, 24) as write:
                for i in range(96):
                    write(np.zeros((18, 32, 3), np.uint8))
                    with np.load(job["motion"] / f"{i:05d}.npz") as frame:
                        np.savez(out / f"controls/{i:05d}.npz", ids=["ball"],
                                 masks=np.full((1, 18, 32), float(frame["ball__present"])))
        else:
            pytest.fail(module)

    monkeypatch.setattr(downstream.sam3d_backend, "installation", lambda *args: args)
    monkeypatch.setattr(runtime, "run_worker", worker)
    monkeypatch.setattr(gpt_tasks, "make_client", lambda args: type("GPT", (), {"complete": staticmethod(client)})())
    return p


@pytest.mark.parametrize("rig", ["direct"], indirect=True)
def test_default_skips_both_reviewers_and_publishes_despite_numeric_mismatch(rig, monkeypatch):
    rig.unauthorized = True
    monkeypatch.setattr(gpt_tasks, "comparison", lambda *a, **kw: pytest.fail("review montage"))
    assert rig.cli("--stop-after", "render") == 0
    assert rig.ledger == [inverse.AUTHOR, editor.AUTHOR, editor.AUTHOR]
    assert read(rig.src / "replay_review.json") == dict(decision="skipped", passed=None,
                                                        numeric_passed=False)
    assert read(rig.src / "replay/metrics.json")["passed"] is False
    assert read(rig.src / "fit.json")["history"] == []
    for name in ("hidden_1", "hidden_2"):
        assert read(rig.output / name / "edit_review.json")["passed"] is None
        assert (rig.drafts / f"{name}.mp4").is_file()
    rig.ledger.clear()
    rig.solver_calls.clear()
    assert rig.cli("--stop-after", "render") == 0
    assert not rig.ledger and not rig.solver_calls
    assert rig.cli("--with-reviews", "--start-at", "replay", "--stop-after", "render") == 1


@pytest.mark.parametrize("rig", ["direct"], indirect=True)
def test_default_resumes_old_rejected_fit_without_repeating_search(rig):
    rig.unauthorized = True
    assert rig.cli("--with-reviews", "--stop-after", "fit") == 1
    previous = read(rig.src / "replay_review.json")
    rig.ledger.clear()
    rig.solver_calls.clear()
    assert rig.cli("--stop-after", "render") == 0
    assert rig.ledger == [editor.AUTHOR, editor.AUTHOR]
    assert len(rig.solver_calls) == 3  # source replay and two edits
    assert read(rig.src / "replay_review.json") == previous
    assert len(list(rig.drafts.glob("*.mp4"))) == 2


def test_two_edits_resume_and_repair(rig):
    p = rig
    p.decisions = [False, True, True]
    assert p.cli("--start-at", "assets", "--stop-after", "render", "--dry-run") == 0
    assert not p.ledger and not p.assets
    assert p.cli("--stop-after", "pose") == 0
    assert p.assets == 1 and not p.ledger
    assert p.cli("--start-at", "program", "--stop-after", "render") == 0
    assert p.ledger == [inverse.AUTHOR, inverse.REVIEW] + [editor.AUTHOR, editor.REVIEW] * 3
    assert p.assets == 1 and read(p.src / "replay/metrics.json")["passed"]
    assert len(list(p.drafts.glob("*.mp4"))) == 2
    assert read(p.output / "hidden_2/edit_review.json")["prefix_frames"] == 48
    assert read(p.output / "hidden_1/edit_review.json")["round"] == 1
    assert read(p.src / "program.json")["bodies"]["ball"]["velocity"][0] == .01
    assert read(p.output / "hidden_1/program.json")["bodies"]["ball"]["velocity"][0] == .012
    p.ledger.clear()
    assert p.cli("--stop-after", "render") == 0
    assert not p.ledger and p.assets == 1
    (p.output / "hidden_2/draft.mp4").write_bytes(b"bad")
    assert p.cli("--stop-after", "render") == 0
    assert p.ledger == [editor.REVIEW]


@pytest.mark.parametrize("rig", [0], indirect=True)
def test_replay_failure_stops_all_editing(rig):
    rig.unauthorized = True
    assert rig.cli("--stop-after", "render") == 1
    assert rig.ledger == [inverse.AUTHOR, inverse.REVIEW]
    assert not rig.drafts.exists() and not read(rig.src / "replay_review.json")["passed"]


@pytest.mark.parametrize("rig", [0], indirect=True)
def test_skip_replay_check_resumes_rejected_fit_and_keeps_diagnostics(rig):
    rig.unauthorized = True
    assert rig.cli("--stop-after", "fit") == 1
    review = read(rig.src / "replay_review.json")
    assert review["passed"] is False
    rig.ledger.clear()
    assert rig.cli("--start-at", "replay", "--stop-after", "render", "--skip-replay-check") == 0
    assert rig.ledger == [editor.AUTHOR, editor.REVIEW] * 2
    assert len(list(rig.drafts.glob("*.mp4"))) == 2
    assert read(rig.src / "replay_review.json") == review
    assert (rig.src / "replay/source_replay.mp4").is_file()
    assert read(rig.src / "replay/metrics.json")["passed"] is False
    records = [json.loads(line) for line in (rig.root / "manifest.jsonl").read_text().splitlines()]
    assert [r["stage"] for r in records if r["status"] == "replay_bypassed"] == ["fit", "replay"]
    assert rig.cli("--stop-after", "replay") == 1


def test_skip_replay_check_does_not_ignore_replay_errors(rig, monkeypatch):
    assert rig.cli("--stop-after", "fit") == 0

    def fail_simulation(*args, **kwargs):
        raise RuntimeError("simulation failed")

    monkeypatch.setattr(downstream.physics, "simulate", fail_simulation)
    assert rig.cli("--start-at", "replay", "--stop-after", "render", "--skip-replay-check") == 1
    last = json.loads((rig.root / "manifest.jsonl").read_text().splitlines()[-1])
    assert (last["stage"], last["status"], last["reason"]) == ("replay", "failed", "simulation failed")
    assert editor.AUTHOR not in rig.ledger


@pytest.mark.parametrize("rig", [0], indirect=True)
def test_skip_replay_check_keeps_edit_review_required(rig):
    assert rig.cli("--stop-after", "fit") == 0
    rig.unauthorized = True
    assert rig.cli("--start-at", "replay", "--stop-after", "render") == 1
    assert read(rig.src / "replay/metrics.json")["passed"] is False
    assert editor.AUTHOR not in rig.ledger
    rig.decisions = [False, True]
    assert rig.cli("--start-at", "edit", "--stop-after", "render", "--skip-replay-check") == 1
    assert read(rig.output / "hidden_1/edit_review.json")["passed"] is False
    assert not (rig.drafts / "hidden_1.mp4").exists()
    assert (rig.drafts / "hidden_2.mp4").is_file()


@pytest.mark.parametrize("rig", [0], indirect=True)
def test_rejected_draft_is_not_exported(rig):
    rig.decisions = [False, True]
    assert rig.cli("--stop-after", "render") == 1
    assert not (rig.drafts / "hidden_1.mp4").exists()
    assert (rig.drafts / "hidden_2.mp4").is_file()
    rig.unauthorized = True
    assert rig.cli("--start-at", "fit", "--stop-after", "render", "--no-resume") == 1
    assert not (rig.drafts / "hidden_2.mp4").exists()
    assert (rig.root / "previous_drafts/secret_scene/hidden_2.mp4").is_file()


def test_frame_intervention_schedule_validation():
    job = dict(substeps=8, scene=dict(frames=96),
               program=dict(bodies={"ball": dict(solver="rigid", fixed=False)}))
    change = dict(op="set", frame_index=24, object_id="ball", property="mass", value=.4)
    delete = dict(op="remove", frame_index=48, object_id="ball")
    job["interventions"] = [change, delete]
    assert interventions.schedule(job) == {192: [change], 384: [delete]}
    for changes in ([dict(change, frame_index=96)], [dict(change, value=-1)],
                    [delete, dict(change, frame_index=49)], [delete, change]):
        job["interventions"] = changes
        with pytest.raises(ValueError):
            interventions.schedule(job)
