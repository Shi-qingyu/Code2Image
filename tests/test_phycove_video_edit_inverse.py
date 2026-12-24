"""Fit a source with a deterministic toy simulator. No weights, GPU or API."""

import json
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from code2image.runtime import write_json
from code2image.video import video_writer
from code2image.video_edit import inverse, inverse_metrics, physics
from code2image.video_edit.cache import read


def candidate(speed=0., *, fit=True):
    return dict(physics=f"""body('floor', gs.materials.Rigid, fixed=True)
body('ball', gs.materials.Rigid, mass=1.0, velocity=[{speed},0,0])""",
                fit_spec=dict(reference_mass_id="ball", assumptions=["fixed reference mass"],
                              variables=[dict(object_id="ball", property="velocity", axis=0,
                                              unit="m/s", min=-.1, max=9.9)] if fit else []))


def review(decision="accept"):
    return dict(decision=decision, diagnosis="synthetic result", first_bad_frame=None)


@pytest.fixture
def demo(tmp_path):
    root = tmp_path / "secret_scene"
    root.mkdir()
    (root / "frames").mkdir()
    (root / "masks/ball").mkdir(parents=True)
    ball = dict(id="ball", shape="sphere", position=[0., 0., 10.], size=[2., 2., 2.],
                dynamic=True, asset="secret_asset")
    floor = dict(id="floor", shape="plane", position=[0., 0., 0.], size=[1., 1., 1.],
                 dynamic=False)
    scene = dict(width=64, height=36, fps=24, frames=10, objects=[ball, floor],
                 K=[[48., 0., 12.], [0., 48., 16.], [0., 0., 1.]], view=np.eye(4).tolist(),
                 background="secret_background")
    write_json(root / "scene.json", scene)
    write_json(root / "frames.json", dict(width=64, height=36, indices=[0, 9]))
    plan = dict(objects=[dict(id="ball", role="free"), dict(id="floor", role="fixed")],
                contact_chain=[])
    write_json(root / "scene_plan.json", plan)
    rows = []
    for i in range(10):
        mask = f"masks/ball/{i:05d}.png"
        Image.new("L", (64, 36), 255).save(root / mask)
        Image.new("RGB", (64, 36)).save(root / f"frames/{i:05d}.png")
        rows.append(dict(id="ball", frame_index=i, confidence=1., status="visible",
                         center_px=[12 + .5 * i, 16], bbox_px=[7 + .5*i, 11, 17 + .5*i, 21],
                         mask_path=mask))
    write_json(root / "tracks.json", dict(tracks=rows))
    pos = np.array([[ball["position"], floor["position"]]] * 10, float)
    pos[:, 0, 0] = np.arange(10) * 2.5 / 24
    np.savez(root / "poses.npz", ids=["ball", "floor"], positions=pos,
             rotations=np.tile(np.eye(3), (10, 2, 1, 1)),
             observed=np.ones((10, 2), bool), confidence=np.ones((10, 2)))
    p = SimpleNamespace(root=root, scene=scene, plan=plan, requests=[], answers=[], trials=[],
                        args=SimpleNamespace(seed=1, fit_trials=3, reviews=1, repairs=1,
                                             max_center_error=.005, max_contact_error=2))

    def ask(task, prompt, *, image):
        assert "secret_" not in prompt
        assert image.is_file()
        p.requests.append((task, prompt))
        return json.dumps(p.answers.pop(0)), {}

    def simulate(scene, program, folder):
        speed = program["bodies"]["ball"]["velocity"][0]
        p.trials.append(speed)
        (folder / "motion").mkdir()
        for i in range(scene["frames"]):
            pos = np.array(scene["objects"][0]["position"])
            pos[0] += i * speed / scene["fps"]
            np.savez(folder / f"motion/{i:05d}.npz", ball__pos=pos, ball__rot=np.eye(3))
        return dict(contacts=[], unfired=[])

    def render(scene, program, folder):
        path = folder / "reference.mp4"
        (folder / "controls").mkdir()
        with video_writer(path, 64, 36, 24) as write:
            for i in range(scene["frames"]):
                np.savez(folder / f"controls/{i:05d}.npz", ids=["ball"], masks=np.ones((1, 36, 64)))
                write(np.zeros((36, 64, 3), dtype=np.uint8))
        return path

    p.client = SimpleNamespace(complete=ask)
    p.run = lambda: inverse.fit(p.args, root, root, p.client, simulate, render)
    return p


def test_observed_only_compiler_repair_bounded_fit_and_freeze(demo):
    p = demo
    illegal = candidate()
    illegal["physics"] += "\nat(0.1, velocity('ball',[1,0,0]))"
    p.answers = [illegal, candidate(), review()]
    inverse.author(p.args, p.root, p.root, p.client)
    assert json.loads(p.requests[0][1])["motion"]["ball"]["early_velocity"] == [2.5, 0., 0.]
    assert "Validation error" in p.requests[1][1]
    p.run()
    assert len(p.requests) == 3 and p.requests[-1][0] == inverse.REVIEW
    assert p.trials == [0., 2.5, -.1]
    fit = read(p.root / "fit.json")
    assert fit["passed"] and fit["metrics"]["median_center_error"] == pytest.approx(0.)
    assert fit["metrics"]["held_out_center_error"] == pytest.approx(0.)
    assert fit["metrics"]["mask_iou"] == 1.
    assert fit["fitted_values"][0]["value"] == 2.5
    program = physics.validated_program(read(p.root / "fitted_scene.json"), p.root)
    assert program["bodies"]["ball"]["velocity"] == [2.5, 0., 0.]
    assert "2.5" not in (p.root / "source_candidate.phys").read_text()


def test_failed_physical_review_reauthors_source_without_changing_observations(demo):
    p = demo
    p.answers = [candidate(fit=False), review("program"), candidate(2.5, fit=False), review()]
    inverse.author(p.args, p.root, p.root, p.client)
    p.run()
    assert p.trials == [0., 2.5]
    assert json.loads(p.requests[2][1])["replay"]["metrics"]["passed"] is False
    assert read(p.root / "replay_review.json")["passed"] is True
    assert read(p.root / "fit.json")["selected_round"] == 1


def test_verbal_acceptance_does_not_override_replay_gate(demo):
    p = demo
    p.args.reviews = 0
    p.answers = [candidate(fit=False), review()]
    inverse.author(p.args, p.root, p.root, p.client)
    p.run()
    result = read(p.root / "replay_review.json")
    assert not result["passed"] and "median center error" in result["diagnosis"]
    assert not p.answers


def test_geometry_failure_returns_to_pose_instead_of_reauthoring(demo):
    p = demo
    p.answers = [candidate(2.5, fit=False), review("pose")]
    inverse.author(p.args, p.root, p.root, p.client)
    p.run()
    result = read(p.root / "replay_review.json")
    assert not result["passed"] and result["numeric_passed"]
    assert result["decision"] == "pose" and p.trials == [2.5]


def test_guaranteed_mismatch_fails_even_if_all_frames_visible(demo):
    p = demo
    p.args.reviews = 0
    p.plan["contact_chain"] = [dict(pair=["ball", "floor"], evidence_frames=[6], confidence=.9)]
    write_json(p.root / "scene_plan.json", p.plan)
    p.answers = [candidate(2.5, fit=False), review()]
    inverse.author(p.args, p.root, p.root, p.client)
    p.run()
    metrics = read(p.root / "fit.json")["metrics"]
    assert not metrics["passed"] and metrics["median_center_error"] == 0
    assert metrics["contacts"]["missing"][0]["pair"] == ["ball", "floor"]


def test_position_fitting_does_not_mutate_registered_scene(demo):
    raw = candidate()
    raw["fit_spec"]["variables"] = [
        dict(object_id="ball", property="position", axis=0, unit="m", min=-1., max=1.)]
    program, spec = inverse._decode(raw, demo.scene, demo.plan)
    scene, updated = inverse._candidate(demo.scene, program, spec["variables"], [.9])
    assert updated == program
    assert scene["objects"][0]["position"][0] == .9
    assert demo.scene["objects"][0]["position"][0] == 0.


def test_gpt_cannot_fit_reference_mass(demo):
    raw = candidate()
    raw["fit_spec"]["variables"] = [
        dict(object_id="ball", property="mass", min=.1, max=2., unit="kg")]
    with pytest.raises(ValueError, match="non-reference mass"):
        inverse._decode(raw, demo.scene, demo.plan)


@pytest.mark.parametrize("change", [
    dict(axis=5), dict(axis=True), dict(property="__class__"), dict(min=.01),
    dict(max=float("inf")), dict(unit="mph"), dict(object_id="floor"),
])
def test_invalid_or_unidentifiable_search_parameters(demo, change):
    raw = candidate()
    raw["fit_spec"]["variables"][0].update(change)
    with pytest.raises(ValueError):
        inverse._decode(raw, demo.scene, demo.plan)


def test_distinct_contact_order_missing_and_late(demo):
    demo.plan["contact_chain"] = [dict(pair=["ball", "floor"], evidence_frames=[2], confidence=.8),
                                  dict(pair=["ball", "wall"], evidence_frames=[7], confidence=.9)]
    demo.scene["objects"].append(dict(id="wall", shape="box"))
    a = dict(time=2 / 24, pair=["floor", "ball"])
    b = dict(time=7 / 24, pair=["ball", "wall"])

    def compare(*events, tolerance=2):
        return inverse_metrics._contacts(demo.scene, demo.plan, dict(contacts=events), tolerance)

    assert compare(a, b)["passed"]
    assert not compare(a)["passed"]
    reverse = compare(dict(b, time=2 / 24), dict(a, time=7 / 24), tolerance=10)
    assert reverse["wrong_order"] and not reverse["passed"]
    assert not compare(dict(a, time=5 / 24), b)["passed"]
