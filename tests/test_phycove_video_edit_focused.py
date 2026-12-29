"""Exercise local selection, cached direct inputs and the H3 handoff."""

import json
from pathlib import Path

import numpy as np
import pytest
from test_phycove_video_edit_direct import prior, state
from test_phycove_video_edit_pipeline import pilot  # noqa: F401

from code2image import runtime
from code2image.video import video_writer
from code2image.video_edit import direct, downstream, focused, gpt_tasks, refine
from code2image.video_edit.__main__ import options
from code2image.video_edit.cache import read


def body(name, *, dynamic=True, support=None, shape="box", **extra):
    return {
        "id": name,
        "dynamic": dynamic,
        "shape": shape,
        "resting_on": support,
        **extra,
    }


def test_local_contact_graph_stops_at_shared_fixed_support():
    floor = body("floor", dynamic=False, shape="plane")
    box = body("box", support="floor", contact_candidates=["puck"])
    puck = body("puck", support="floor")
    spare = body("spare", support="floor")
    scene = {"objects": [floor, box, puck, spare]}
    plan = focused.local_plan(
        scene, scene, {"events": []}, [{"object_id": "box", "property": "mass"}], []
    )
    assert plan["draw"] == plan["remove"] == ["box", "puck"]
    assert plan["retained"] == ["spare"]
    assert plan["collision_only"] == ["floor"]
    global_edit = focused.local_plan(
        scene,
        scene,
        {"events": []},
        [{"object_id": "world", "property": "gravity"}],
        [],
    )
    assert "spare" in global_edit["dynamic"]


def test_plan_removing_a_fill_keeps_support_and_resimulates_car():
    tank = body("vessel", dynamic=False)
    car = body("car")
    initial = {"objects": [tank, car, body("fill", fill={"container": "vessel"})]}
    edited = {"objects": [tank, car]}
    plan = focused.local_plan(
        initial,
        edited,
        {"events": []},
        [{"object_id": "fill", "property": "presence"}],
        [["car", "vessel"]],
    )
    assert plan["remove"] == ["car", "fill"]
    assert plan["draw"] == ["car"] and plan["collision_only"] == ["vessel"]
    assert plan["reference"] == ["car", "fill", "vessel"]


def test_preset_only_matches_exact_source_and_edit():
    scene = {
        "width": 640,
        "height": 360,
        "fps": 24,
        "frames": 96,
        "objects": [body("car"), body("tank")],
    }
    sha = "11dc7e5465ab6287c928430e23ed5a1de44afc56d0ba1fe79eeff50fce437de6"
    key = "fish_tank_toy/edit_delete_water"
    edit = {
        "property": "presence",
        "op": "remove",
        "frame_index": 0,
        "object_id": "water",
    }
    assert focused.calibration(key, sha, scene, [edit]) == key
    assert not focused.calibration(key, "another", scene, [edit])
    assert not focused.calibration(key, sha, scene, [dict(edit, frame_index=15)])


def test_protect_frozen_run_and_reject_unsupported_modes(tmp_path):
    inputs = str(tmp_path / "predicted/simulation")
    base = ["run", "--workflow", "focused"]
    for flags in (
        ["--reuse-direct-run", inputs, "--out", str(tmp_path)],
        ["--stop-after", "simulate"],
        ["--asset-mode", "compound"],
        ["--stop-after", "render", "--request-only"],
    ):
        with pytest.raises(SystemExit):
            options(base + flags)


def test_new_then_frozen_run_and_cache_invalidation(pilot, monkeypatch):  # noqa: F811
    p = pilot
    p.cmd.extend(["--workflow", "focused", "--devices", "0,1"])
    assert p.cli("--stop-after", "scene") == 0
    written = []

    class Author:
        def complete(self, instructions, prompt, *, image):
            if instructions == direct.AUTHOR:
                return json.dumps(state()), {}
            return json.dumps(
                {
                    "patch": {
                        "schema_version": 1,
                        "edits": [
                            {
                                "op": "scale",
                                "object_id": "ball",
                                "frame_index": 0,
                                "property": "mass",
                                "factor": 2,
                            }
                        ],
                    },
                    "checks": {
                        "schema_version": 1,
                        "prefix_frames": 0,
                        "inspect_pairs": [["ball", "floor"]],
                        "allowed_fields": ["ball.mass"],
                    },
                }
            ), {}

    def worker(python, module, job, device, **kwargs):
        out = Path(job["out"])
        if module == "video_edit.assets":
            (out / "assets").mkdir()
            for rel in ("assets/ball.npz", "background.png", "background_mask.png"):
                (out / rel).write_bytes(b"asset")
            runtime.write_json(out / "scene_assets.json", prior())
            runtime.write_json(out / "camera.json", {})
            return
        assert module == "video_edit.focused_worker" and job["engine"] == "mujoco"
        assert job["plan"]["remove"] == ["ball"] and job["plan"]["collision_only"] == [
            "floor"
        ]
        assert job["original"]["bodies"]["ball"]["mass"] == 0.5
        assert job["program"]["bodies"]["ball"]["mass"] == 1.0
        with video_writer(out / "draft.mp4", 32, 18, 24) as emit:
            for _ in range(96):
                emit(np.zeros((18, 32, 3), np.uint8))
        runtime.write_json(out / "metrics.json", {})
        written.append(job["case"])

    monkeypatch.setattr(gpt_tasks, "make_client", lambda args: Author())
    monkeypatch.setattr(downstream.sam3d_backend, "installation", lambda *args: args)
    monkeypatch.setattr(runtime, "run_worker", worker)
    handoff = []

    def h3(args, cases):
        assert (args.noise_schedule, args.noise_strength) == ("exact", 0.8)
        for case in cases:
            assert (
                args.out / args.mode / args.split / "drafts" / (case.name + ".mp4")
            ).is_file()
            handoff.append(case.name)

    monkeypatch.setattr(refine, "run", h3)
    assert p.cli() == 0 and len(written) == 2 and len(handoff) == 2
    for case in handoff:
        assert read(p.root / "cases" / case / "focused/plan.json")["engine"] == "mujoco"
    assert p.cli() == 0 and len(written) == 2
    flags = [
        "--reuse-direct-run",
        str(p.root),
        "--out",
        str(p.root.parents[1] / "second"),
    ]
    assert p.cli(*flags) == 0 and len(written) == 4
    assert p.cli(*flags) == 0 and len(written) == 4
    p.manifest["edits"][0]["prompts"]["quantitative"]["en"] = "changed instruction"
    runtime.write_json(p.mpath, p.manifest)
    handoff.clear()
    assert p.cli(*flags) == 1 and handoff == ["secret_scene/hidden_2"]


def test_elastic_contact_stays_on_plane_and_respects_pair_friction(tmp_path):
    pytest.importorskip("mujoco")
    from code2image.video_edit.focused_rigid import solve

    obj = body("ball", shape="sphere", size=[0.2] * 3, position=[0, 0, 0.101])
    support = body(
        "floor", dynamic=False, shape="plane", size=[10, 10, 0.01], position=[0] * 3
    )
    scene = {"frames": 24, "fps": 24, "objects": [obj, support]}
    b = {
        "fixed": False,
        "velocity": [0.2, 0.0, 0.0],
        "angular_velocity": [0] * 3,
        "mass": 1.0,
        "friction": 0.12,
        "restitution": 0.94,
    }
    program = {
        "gravity": [0, 0, -9.81],
        "bodies": {"ball": b, "floor": dict(b, fixed=True, friction=0.72)},
    }
    q, stats = solve(
        scene, program, {}, {("ball", "friction")}, 48, tmp_path / "model.xml"
    )
    assert stats["contacts"]["ball/floor"]["mu"] == pytest.approx(0.12)
    assert q["ball"].shape == (24, 12)
    assert np.allclose(q["ball"][:, 2], 0.1, atol=0.003)
    assert stats["max_penetration_mm"] < 2
