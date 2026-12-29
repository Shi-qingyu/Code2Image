"""Material fitting, physical edits and replay checks without model dependencies."""

from copy import deepcopy

import numpy as np
import pytest

from code2image.genesis_program import compile_program
from code2image.runtime import write_json
from code2image.video_edit import editor, interventions, inverse, inverse_metrics, physics
from code2image.video_edit.patch import apply_patch


@pytest.fixture
def mixed():
    scene = dict(frames=4, fps=24, objects=[
        dict(id=k, dynamic=k != "floor", position=[i, 0, 1], size=[.1]*3,
             shape="plane" if k == "floor" else "box", asset=k + ".npz")
        for i, k in enumerate(("floor", "ball", "foam", "water", "dough", "pile"))])
    source = """
body("floor",gs.materials.Rigid,fixed=True)
body("ball",gs.materials.Rigid,mass=1)
body("foam",gs.materials.MPM.Elastic,young=12000,poisson=.2)
body("water",gs.materials.MPM.Liquid,density=1000,kinematic_viscosity=1e-6)
body("dough",gs.materials.MPM.ElastoPlastic,yield_stress=500)
body("pile",gs.materials.MPM.Sand,friction_angle=30)
"""
    plan = dict(objects=[dict(id=o["id"], role="free") for o in scene["objects"]])
    return scene, source, plan


@pytest.mark.parametrize("key,field,unit,value", [
    ("foam", "young", "Pa", 18000), ("dough", "yield_stress", "Pa", 600),
    ("pile", "friction_angle", "deg", 36), ("water", "kinematic_viscosity", "m^2/s", 1e-4),
    ("water", "density", "kg/m^3", 1200), ("foam", "poisson", "1", .4),
])
def test_fit_and_edit_material(mixed, key, field, unit, value):
    scene, source, plan = mixed
    spec = dict(reference_mass_id="ball", assumptions=["fixed mass"], variables=[
        dict(object_id=key, property=field, unit=unit, min=value/200, max=value)])
    program, _ = inverse._decode(dict(physics=source, fit_spec=spec), scene, plan)
    assert compile_program(physics.serialize_program(program), scene) == program
    original = deepcopy(program)
    _, fitted = inverse._candidate(scene, program, spec["variables"], [value])
    assert fitted["bodies"][key][field] == value
    change = dict(object_id=key, property=field, op="scale", factor=2, frame_index=0)
    _, edited, timeline, diff = apply_patch(scene, program, dict(schema_version=1, edits=[
        change, dict(change, frame_index=2, factor=.5)]))
    before = original["bodies"][key][field]
    assert edited["bodies"][key][field] == before * 2
    assert diff["changes"][1]["after"] == before
    job = dict(program=edited, scene=scene, interventions=timeline, substeps=8)
    assert interventions.schedule(job)[16][0]["value"] == before
    assert program == original


@pytest.mark.parametrize("key,field", [
    ("foam", "mass"), ("water", "friction"), ("water", "yield_stress"),
    ("pile", "kinematic_viscosity"), ("ball", "young"), ("dough", "friction_angle"),
])
def test_no_inactive_fields(mixed, key, field):
    scene, source, _ = mixed
    program = compile_program(source, scene)
    edit = dict(object_id=key, property=field, op="set", value=1., frame_index=1)
    with pytest.raises(ValueError):
        apply_patch(scene, program, dict(schema_version=1, edits=[edit]))
    with pytest.raises(ValueError):
        interventions.schedule(dict(program=program, scene=scene, interventions=[edit], substeps=2))


def test_no_rigid_substitution_and_removal(mixed):
    scene, source, plan = mixed
    spec = dict(reference_mass_id="ball", assumptions=["fixed mass"], variables=[])
    plan["objects"][3]["simulation_material"] = "liquid"
    with pytest.raises(ValueError, match="expected liquid"):
        inverse._decode(dict(physics=source.replace("MPM.Liquid,density=1000,kinematic_viscosity=1e-6",
                                                   "Rigid"), fit_spec=spec), scene, plan)
    program = compile_program(source, scene)
    edit = dict(object_id="water", op="remove", frame_index=0)
    _, edited, _, _ = apply_patch(scene, program, dict(schema_version=1, edits=[edit]))
    assert set(edited["bodies"]) == set(program["bodies"]) - {"water"}
    assert edited["bodies"]["foam"]["solver"] == "mpm"


def test_particle_replay_metrics_and_prefix(tmp_path):
    scene = dict(frames=2, fps=24, width=100, height=100, K=[[50,0,50],[0,50,50],[0,0,1]],
                 view=np.eye(4).tolist(), objects=[dict(id="water", dynamic=True, shape="box")])
    source, case = tmp_path / "source", tmp_path / "edit"
    (source / "replay/motion").mkdir(parents=True)
    (case / "motion").mkdir(parents=True)
    write_json(source / "frames.json", dict(width=100, height=100))
    write_json(source / "scene_plan.json", dict(contact_chain=[]))
    write_json(source / "tracks.json", dict(tracks=[
        dict(frame_index=i, id="water", status="visible", center_px=[50,50],
             bbox_px=[45,45,55,55], confidence=1.) for i in range(2)]))
    pts = np.array([[-.1,-.1,1.],[.1,.1,1.]])
    gradients = np.repeat(np.eye(3)[None], 2, axis=0)
    for folder in (source / "replay", case):
        for i in range(2):
            np.savez(folder / f"motion/{i:05d}.npz", water__particles=pts, water__F=gradients)
    physics.check_motion(scene, case)
    events = dict(events=[], contacts=[])
    stats = inverse_metrics.evaluate(source, scene, case, events)
    assert stats["passed"] and stats["median_center_error"] == 0 and stats["terms"]["support"] == 0
    diff = dict(changes=[dict(op="set", object_id="water", property="density",
                              before=1, after=2, frame_index=1)])
    assert not editor._audit_motion(source, case, scene, diff, events)[2]
    np.savez(case / "motion/00000.npz", water__particles=pts, water__F=gradients*2)
    assert editor._audit_motion(source, case, scene, diff, events)[2]
    np.savez(case / "motion/00001.npz", water__particles=pts[:1], water__F=gradients[:1])
    with pytest.raises(ValueError, match="invalid particle"):
        physics.check_motion(scene, case)


def test_unsegmented_fill_has_no_measured_error(tmp_path):
    water = dict(id="water", dynamic=True, shape="mesh", reconstruction=dict(proxy="cavity"),
                 fill=dict(container="cup"))
    cup = dict(id="cup", dynamic=False, shape="mesh")
    scene = dict(frames=1, fps=24, width=100, height=100, K=np.eye(3).tolist(),
                 view=np.eye(4).tolist(), objects=[cup, water])
    write_json(tmp_path / "tracks.json", dict(tracks=[]))
    write_json(tmp_path / "frames.json", dict(width=100, height=100))
    write_json(tmp_path / "scene_plan.json", dict(contact_chain=[]))
    (tmp_path / "motion").mkdir()
    np.savez(tmp_path / "motion/00000.npz", water__particles=np.array([[0., 0., 1.]]))
    metrics = inverse_metrics.evaluate(tmp_path, scene, tmp_path, dict(contacts=[]))
    assert not metrics["passed"] and metrics["median_center_error"] is None
    assert metrics["by_object"]["water"]["coverage"] == 0
    del water["reconstruction"]
    with pytest.raises(ValueError, match="No visible"):
        inverse_metrics.evaluate(tmp_path, scene, tmp_path, dict(contacts=[]))


def test_position_fit_preserves_fill_offset(mixed):
    scene, source, _ = mixed
    vessel, water = scene["objects"][1], scene["objects"][3]
    water.update(fill=dict(container=vessel["id"]), position=[1, 0, .99])
    variables = [dict(object_id=vessel["id"], property="position", axis=0)]
    fitted, _ = inverse._candidate(scene, compile_program(source, scene), variables, [1.05])
    assert fitted["objects"][3]["position"] == [1.05, 0., .99]
    assert water["position"] == [1, 0, .99]


@pytest.mark.parametrize("section", ["round", "rectangular"])
def test_closed_vessel_and_separate_initial_fill(section):
    from collections import Counter
    from code2image.video_edit.assets import _vessel

    vertices, faces, size, dz = _vessel([.16, .18, .2], section, .6)
    assert np.all(size > 0) and np.all(size < [.16, .18, .2])
    assert -.1 < dz - size[2] / 2 < dz + size[2] / 2 < .1
    edges = Counter((f[i], f[(i+1) % 3]) for f in faces for i in range(3))
    assert all(n == 1 and edges[b, a] == 1 for (a, b), n in edges.items())
    assert np.isfinite(vertices).all()


def test_kinematic_viscosity_multiplier(mixed):
    scene, source, _ = mixed
    instruction = "From frame 1 onwards, increase the water's kinematic viscosity to 100 times its original value."
    change = dict(object_id="water", property="kinematic_viscosity", op="scale", factor=100, frame_index=0)
    patch = dict(schema_version=1, edits=[change])
    editor._validate_instruction(instruction, patch)
    _, output, _, _ = apply_patch(scene, compile_program(source, scene), patch)
    assert output["bodies"]["water"]["kinematic_viscosity"] == pytest.approx(.0001)
    with pytest.raises(ValueError, match="kinematic_viscosity"):
        editor._validate_instruction(instruction, dict(edits=[dict(change, property="young")]))


def test_particle_gaussian_binding(monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("scipy")
    from code2image import genesis_render as renderer

    monkeypatch.setattr(renderer, "_tensor", lambda x: torch.as_tensor(x, dtype=torch.float32))
    obj = dict(id="fluid", position=[1, 0, 0], asset_scale=[2, 1, 1],
               rotation=[[0,-1,0],[1,0,0],[0,0,1]])
    initial = dict(fluid__particles=np.array([[1, 2, 0], [1, -2, 0]]),
                   fluid__F=np.tile(np.eye(3), (2,1,1)))
    asset = dict(means=np.array([[1.,0,0]]), covariances=np.eye(3)[None])
    model = renderer._Body(obj, "mpm", asset, initial, neighbors=1)
    motion = dict(initial, fluid__particles=np.array([[2,3,0],[1,-5,0]]))
    pos, cov = torch.empty(1, 3), torch.empty(1, 3, 3)
    model.place(motion, pos, cov)
    torch.testing.assert_close(pos, torch.tensor([[2.,3.,0.]]))
    torch.testing.assert_close(cov[0], torch.diag(torch.tensor([1.,4.,1.])))


def test_worker_receives_mpm_settings(mixed, tmp_path, monkeypatch):
    from code2image.video_edit.__main__ import options

    scene, source, _ = mixed
    cfg = options(["run", "--particle-size", ".005", "--grid-density", "128",
                   "--mpm-bounds", "-2", "-2", "-1", "6", "2", "3"])
    assert cfg.mpm_bounds == [[-2, -2, -1], [6, 2, 3]]
    with pytest.raises(SystemExit):
        options(["run", "--mpm-bounds", "1", "1", "1", "1", "2", "3"])

    def worker(python, module, job, devices):
        assert module == "genesis_sim"
        assert job["particle_size"] == .005 and job["grid_density"] == 128
        assert job["mpm_bounds"] == cfg.mpm_bounds
        (tmp_path / "motion").mkdir()
        frame = {}
        for name, body in job["program"]["bodies"].items():
            if body["solver"] == "mpm":
                frame[name + "__particles"] = np.zeros((3, 3))
                frame[name + "__F"] = np.tile(np.eye(3), (3, 1, 1))
            else:
                frame[name + "__pos"] = np.zeros(3)
                frame[name + "__rot"] = np.eye(3)
        for i in range(scene["frames"]):
            np.savez(tmp_path / f"motion/{i:05}.npz", **frame)
        write_json(tmp_path / "events.json", dict(events=[], contacts=[], interventions=[]))

    monkeypatch.setattr(physics.runtime, "run_worker", worker)
    physics.simulate(cfg, scene, compile_program(source, scene), tmp_path)


@pytest.mark.parametrize("section", ["round", "rectangular"])
def test_open_top_and_wall_response(section):
    torch = pytest.importorskip("torch")
    cavity = dict(section=section, rim=1., bottom=0.)
    # Crossing the bottom, crossing the wall, leaving the rim, falling outside.
    points = torch.tensor([[0.,0.,-.01],[1.1,0.,.5],[0.,0.,1.1],[1.5,0.,.5]])
    velocity = torch.tensor([[1.,0.,-1.],[1.,1.,0.],[0.,0.,1.],[0.,0.,-1.]])
    inside = interventions.project_fill(points, velocity, torch.tensor([True,True,True,False]),
                                         torch.ones(2), cavity)
    assert inside.tolist() == [True, True, False, False]
    torch.testing.assert_close(points, torch.tensor([[0.,0.,0.],[1.,0.,.5],[0.,0.,1.1],[1.5,0.,.5]]))
    torch.testing.assert_close(velocity, torch.tensor([[1.,0.,0.],[0.,1.,0.],[0.,0.,1.],[0.,0.,-1.]]))
