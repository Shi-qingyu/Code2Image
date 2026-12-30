import json
from itertools import product
from pathlib import Path

import numpy as np
import pytest

from code2image.mspr import pipeline
from code2image.mspr.__main__ import main
from code2image.mspr.binding import bind_visual_asset, load_binding
from code2image.mspr.geometry import Geometry
from code2image.mspr.planner import Planner
from code2image.mspr.simulation import compile_plan, run_simulation, verify_simulation
from code2image.runtime import write_json
from code2image.video_edit.cache import read


@pytest.fixture
def setup(tmp_path):
    source, out = tmp_path / "source", tmp_path / "out"
    source.mkdir()
    out.mkdir()
    scene = dict(frames=96, fps=24, objects=[])
    for name, size in [("bar", [.3, .03, .002]), ("disk", [.01, .01, .001])]:
        xyz = np.array(list(product(np.linspace(-.5, .5, 7), [-.5, .5], [-.5, .5]))) * size
        np.savez(source / f"{name}.npz", means=xyz, colors=np.ones_like(xyz), opacities=np.ones(len(xyz)),
                 covariances=np.tile(np.diag([4., 2., 1.])*1e-6, (len(xyz), 1, 1)))
        scene["objects"].append(dict(id=name, asset=f"{name}.npz", position=[.3, .4, .5]))
    write_json(source / "scene_assets.json", scene)
    return Geometry(source, out), scene


def specimen():
    beam = read(Path(__file__).resolve().parents[1] / "examples/mspr_beam.json")
    return dict(beam, object_id="bar", visual_asset="bar.npz")


def payload():
    return dict(object_id="extra", clone_from="disk", binding="beam_rigid",
                physical_proxy=dict(type="attached_mass", mass=.006, parent="bar", u=.5,
                                    offset_m=[0., 0., .0015]))


class Client:
    def __init__(self, replies):
        self.responses = iter(replies)
        self.requests = []

    def complete(self, system, text, *, image):
        self.requests.append((json.loads(text), image))
        item = next(self.responses)
        return item if isinstance(item, str) else json.dumps(item), {}


def execute(setup, replies, budget=3, grounding=None):
    geometry, scene = setup
    client = Client(replies)
    planner = Planner(client, geometry, scene, grounding or {}, "edit")
    report = pipeline.run(planner, geometry, scene, grounding or {}, instruction="edit",
                          max_corrections=budget)
    return client.requests, report, read(geometry.out / "trace.json")


def test_tools_correction_and_early_pass(setup):
    query = {"tools": [{"name": n, "object_id": "bar"} for n in ("render_multiview", "estimate_dimensions")]}
    grounding = dict(objects=[dict(id="disk", roles=["prototype"])], new_object=True)
    calls, report, trace = execute(setup, [query, specimen(), {"objects": [payload(), specimen()]}],
                                   grounding=grounding)
    assert len(calls) == 3 and calls[1][1].is_file()
    assert calls[1][0]["tool_history"][1]["result"]["size_m"][0] == pytest.approx(.3)
    assert calls[2][0]["previous_attempt"]["issues"][0]["category"] == "instruction"
    assert str(setup[0].source) not in json.dumps([p for p, _ in calls])
    assert trace["corrections"] == trace["selected_round"] == 1
    assert report["status"] == "checks_passed"
    assert report["metrics"]["bar"]["attached_mass_kg"] == .006
    assert report["metrics"]["bar"]["first_frequency_hz"] < 5.1
    assert report["bindings"]["bar"]["motion_shape"] == [96, 31, 7]


@pytest.mark.parametrize("budget", [0, 1, 2, 3])
def test_budget_includes_malformed_candidates_and_mandatory_final_run(setup, monkeypatch, budget):
    calls = []
    original = pipeline.run_simulation

    def counted(*args):
        calls.append(args[0]["objects"][0]["physical_proxy"]["type"])
        return original(*args)

    monkeypatch.setattr(pipeline, "run_simulation", counted)
    bad = specimen()
    bad["physical_proxy"]["geometry"]["segments"] = 10**8
    replies = ["malformed", {"object_id": "../file"}, bad, "NaN", specimen()]
    requests, report, trace = execute(setup, replies, budget)
    assert len(requests) == 1 + budget
    assert trace["corrections"] == budget
    assert report["status"] == "fallback" and report["issues"]
    assert trace["fallback"] and trace["selected_round"] is None
    assert calls == ["fixed"]


def test_failed_executable_candidate_and_no_fifth_attempt(setup, monkeypatch):
    calls = []
    original = pipeline.run_simulation

    def counted(*args):
        calls.append(args[0]["objects"][0]["physical_proxy"]["type"])
        return original(*args)

    monkeypatch.setattr(pipeline, "run_simulation", counted)
    bad = specimen()
    bad["intervention"][0]["displacement"][-1] = -.08
    requests, report, trace = execute(setup, [bad, bad, bad, {}, specimen()])
    assert len(requests) == 4 and trace["corrections"] == 3
    assert calls == ["elastic_beam"] * 4  # three valid trials plus a separate final solve
    assert report["status"] == "unverified" and report["selected_round"] == 2
    assert report["issues"][0]["category"] == "geometry"
    with pytest.raises(ValueError):
        execute(setup, [], budget=4)


def test_read_only_tool_requests_cannot_extend_loop(setup):
    query = {"tools": [{"name": "run_simulation", "object_id": "bar"}]}
    calls, report, _ = execute(setup, [query]*12)
    assert len(calls) <= 6 and report["status"] == "fallback"
    assert "error" in calls[1][0]["tool_history"][0]["result"]


def test_rest_pose_covariance_and_attached_clone(setup, tmp_path):
    geometry, scene = setup
    plan = {"objects": [payload(), specimen()]}
    motions, _ = run_simulation(plan, scene["frames"], scene["fps"])
    bindings = bind_visual_asset(plan, geometry)
    for name, b in bindings.items():
        np.testing.assert_allclose(b.weights.sum(1), 1)
        assert np.all(b.weights >= 0)
        base = b.pose(motions[name][0])
        for field, original in b.cloud.items():
            np.testing.assert_allclose(base[field], original, atol=1e-12)
        b.save(tmp_path / "binding.npz", motions[name])
        loaded, m = load_binding(tmp_path / "binding.npz")
        posed = loaded.pose(m[7])
        assert np.min(np.linalg.eigvalsh(posed["covariances"])) > 0
        assert np.max(abs(posed["covariances"] - base["covariances"])) > 1e-8
        np.testing.assert_array_equal(posed["colors"], base["colors"])
        np.testing.assert_array_equal(posed["opacities"], base["opacities"])
        assert posed["means"][:, 2].mean() < base["means"][:, 2].mean()
    np.testing.assert_allclose(motions["extra"][:, 0], motions["bar"][:, 15])
    np.testing.assert_allclose(bindings["extra"].cloud["means"].mean(0), [.3, .4, .5015])


def test_world_force_fractional_intervals_and_clone_validation(setup):
    spec = dict(object_id="bar", physical_proxy=dict(type="translation", mass=2.),
                intervention=[dict(type="force", vector=[2., 0., 0.], time=.05, duration=.1)], binding="rigid")
    plan = compile_plan(spec, {"bar": "bar.npz"}, 1)
    motions, _ = run_simulation(plan, 3, 10)
    np.testing.assert_allclose(motions["bar"][:, 0, 0], [0., .00125, .01])
    binding = bind_visual_asset(plan, setup[0])["bar"]
    np.testing.assert_allclose(binding.pose(motions["bar"][2])["means"].mean(0), [.31, .4, .5])
    for extra in [dict(clone_from="bar"), dict(visual_asset="/tmp/x.npz"), dict(binding="beam_skinning"),
                  dict(intervention=[dict(type="release", time=2)]), dict(unimplemented="ignored")]:
        with pytest.raises(ValueError):
            compile_plan(dict(spec, **extra), {"bar": "bar.npz"}, 1)


@pytest.mark.parametrize("index", [0, 11, 95])
def test_removal_corrects_wrong_time_and_uses_source_prefix(setup, monkeypatch, index):
    def proposal(frame):
        return dict(object_id="disk", physical_proxy={"type": "fixed"}, binding="rigid",
                    intervention=[dict(type="remove", frame_index=frame)])

    geometry, scene = setup
    edit = f"From frame {index+1} onwards, remove the disk from the scene."
    grounding = dict(objects=[dict(id="disk", roles=["target"])], new_object=False)
    client = Client([dict(proposal(index), intervention=[]), proposal((index+1) % 96), proposal(index)])
    planner = Planner(client, geometry, scene, grounding, edit)

    def render(source, out, scene, redraw, frames, *, starts, removals):
        assert redraw == ["disk"] and removals == {"disk": index} and not starts
        assert list(frames) == [[]] * 96
        return dict(removed_from_frame=removals, frames_with_assets=0)

    monkeypatch.setattr("code2image.mspr.render.render", render)
    report = pipeline.run(planner, geometry, scene, grounding, instruction=edit, render_video=True)
    assert report["status"] == "checks_passed" and report["corrections"] == 2
    assert report["bindings"]["disk"] == dict(source_before_removal=True, remove_frame=index, gaussians=0)
    assert report["render"]["removed_from_frame"] == {"disk": index}
    assert not list(geometry.out.glob("binding_*.npz"))
    for request, _ in client.requests[1:]:
        assert f"frame_index {index}" in request["previous_attempt"]["issues"][0]["detail"]


def test_removal_rejects_invalid_actions_and_flags_non_targets():
    assets = {"bar": "bar.npz", "disk": "disk.npz"}
    action = dict(type="remove", frame_index=3)
    spec = dict(object_id="bar", physical_proxy={"type": "fixed"}, binding="rigid", intervention=[action])
    bad = [
        dict(object_id="copy", clone_from="bar", physical_proxy=dict(type="fixed", position_m=[1, 1, 1])),
        dict(physical_proxy=dict(type="fixed", position_m=[1, 1, 1])),
        dict(physical_proxy=dict(type="translation", mass=1)),
        dict(intervention=[action, action]), dict(intervention=[dict(action, time=0)]),
        *[dict(intervention=[dict(action, frame_index=i)]) for i in (4, -1, True, 2.5, "0")],
    ]
    for change in bad:
        with pytest.raises(ValueError):
            compile_plan(dict(spec, **change), assets, .3, fps=10)
    plan = compile_plan(spec, assets, .3, fps=10)
    motions, metrics = run_simulation(plan, 4, 10)
    grounding = {"objects": [dict(id="bar", roles=["support"]), dict(id="disk", roles=["target"])]}
    issues = verify_simulation(plan, motions, metrics, 10, grounding)
    assert any(i["object_id"] == "bar" and i["category"] == "instruction" for i in issues)


def test_verifier_faults(setup):
    plan = {"objects": [specimen()]}
    motion, metrics = run_simulation(plan, 96, 24)
    motion["bar"][7, 8, 0] = 0
    metrics["bar"].update(max_anchor_drift_m=.01, max_relative_energy_increase=10.)
    issues = verify_simulation(plan, motion, metrics, 24, {"new_object": True})
    assert {i["category"] for i in issues} == {"geometry", "numerical", "physical", "instruction"}


def test_offline_cli_and_immutable_source(setup, tmp_path):
    geometry, _ = setup
    source = geometry.source
    original = {file: file.read_bytes() for file in source.iterdir()}
    proposal = tmp_path / "models.json"
    write_json(proposal, [dict(specimen(), object_id="missing"), specimen()])
    args = ["--source-dir", str(source), "--out", str(geometry.out), "--proposal", str(proposal),
            "--instruction", "Depress the free end and release it."]
    main(args)
    assert read(geometry.out / "simulation.json")["selected_round"] == 1
    assert original == {file: file.read_bytes() for file in source.iterdir()}
    with pytest.raises(SystemExit):
        main(args)
    with pytest.raises(SystemExit):
        main(args + ["--max-corrections", "4"])


def test_keyframe_colors_respect_depth_mask_and_do_not_modify_source(setup):
    from PIL import Image

    geometry, _ = setup
    path = geometry.source
    (path / "frames").mkdir()
    (path / "masks/bar").mkdir(parents=True)
    Image.new("RGB", (5, 5), (0, 180, 0)).save(path / "frames/00000.png")
    mask = np.zeros((5, 5), dtype=np.uint8)
    mask[2, 2] = 255
    Image.fromarray(mask).save(path / "masks/bar/00000.png")
    geometry.scene.update(view=np.eye(4), source_K=np.array([[10, 0, 2], [0, 10, 2], [0, 0, 1]]))
    geometry.objects["bar"].update(keyframe=0, position=[0, 0, 1.])
    spec = {"objects": [specimen()]}
    binding = bind_visual_asset(spec, geometry, source_colors=True)["bar"]
    assert 0 < binding.projected_colors < len(binding.cloud["means"])
    assert np.sum(binding.cloud["colors"][:, 0] == 0) == binding.projected_colors
    assert np.all(bind_visual_asset(spec, geometry)["bar"].cloud["colors"] == 1)


def test_stale_roles_are_not_reused_for_a_new_instruction(setup):
    from code2image.mspr.planner import observations

    path = setup[0].source
    write_json(path / "grounding.json", dict(instruction="first", new_object=True))
    write_json(path / "inventory.json", {"objects": []})
    assert observations(path, "first")["new_object"]
    assert observations(path, "second") == {"objects": []}


def test_attachment_time_updates_binding_and_frequencies(setup):
    child = payload()
    child["physical_proxy"]["time"] = .26
    _, report, _ = execute(setup, [{"objects": [specimen(), child]}])
    assert report["bindings"]["extra"]["start_frame"] == 7
    metrics = report["metrics"]["bar"]
    assert metrics["first_frequency_hz"] > metrics["final_first_frequency_hz"]
