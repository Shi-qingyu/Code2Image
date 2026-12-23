import io
import json
from pathlib import Path

import numpy as np
import pytest

from code2image.bench import phycove_draft as draft, phycove_render as run
from code2image.runtime import write_json
from code2image.video import video_writer


def camera(**values):
    return dict(dict(resolution=[1280, 720], projection="perspective", sensor_fit="AUTO",
                     lens_mm=36., sensor_width_mm=36., shift_x=0., shift_y=0.), **values)


def state(x=0., z=-3.):
    pose = np.eye(4)
    pose[:3, 3] = [x, 0, z]
    return dict(matrix_world=pose.tolist(), present=True)


def test_blender_projection_and_depth_order():
    cam = draft.Camera(camera(shift_y=-.16))
    assert cam.project(np.array([.5, 0., 2.])) == pytest.approx([479.5, 77.1])
    cam = draft.Camera(camera())
    frame = dict(camera_matrix_world=np.eye(4), ball=state(z=-2.), block=state())
    bodies = {"ball": ("sphere", np.full(3, .2)), "block": ("box", np.full(3, .3))}
    rgb = draft.draw(cam, bodies, frame)
    assert rgb[180, 320, 0] > rgb[180, 320, 2]  # sphere in front of box
    frame["ball"] = dict(present=False, matrix_world=None)
    rgb = draft.draw(cam, bodies, frame)
    assert rgb[180, 320, 0] < rgb[180, 320, 2]
    frame["block"] = state(x=6)
    assert np.all(draft.draw(cam, bodies, frame) == 229)
    ortho = draft.Camera(camera(projection="orthographic", ortho_scale=2.))
    assert ortho.project(np.array([.5, 0., 3.])) == pytest.approx([479.5, 179.5])
    frame.update(ball=state(x=.5, z=-10), block=state(x=-.5, z=-1.))
    rgb = draft.draw(ortho, bodies, frame)
    assert rgb[180, 479, 0] > rgb[180, 479, 2]
    assert rgb[180, 159, 2] > rgb[180, 159, 0]


def setup_case(root):
    edit = dict(global_id="rebound/remove", scene="rebound", case_id="remove",
                duration_sec=4, interaction_category="rigid_rigid", ground_truth="transforms.json",
                prompts={"quantitative": {"en": "Remove the ball from frame 49."}},
                source_video="source.mp4", edited_video="target.mp4")
    frames = [dict(frame_index=i + 1, time_sec=i/24, camera_matrix_world=np.eye(4).tolist(),
                   ball=state() if i < 48 else dict(present=False, matrix_world=None))
              for i in range(96)]
    write_json(root / "transforms.json",
               dict(scene="rebound", case_id="remove", fps=24, camera=camera(),
                    objects={"ball": dict(kind="rigid", radius=.12)}, frames=frames))
    write_json(root / "benchmark_manifest.json", dict(edits=[edit]))
    with video_writer(root / "source.mp4", 160, 90, 24) as write:
        for _ in frames:
            write(np.full((90, 160, 3), 80, np.uint8))
    (root / "checkpoint").mkdir()
    (root / "checkpoint/config.json").write_text("{}")
    return run.options(["run", "--data", str(root), "--out", str(root / "results"),
                        "--case", edit["global_id"], "--pe-model", str(root / "checkpoint"),
                        "--devices", "3,5", "--arms", *run.ARMS, "--ref2va-url", "http://mock"])


def test_dual_and_matched_controls_run_without_target_rgb(tmp_path, monkeypatch):
    args = setup_case(tmp_path)
    edit, = run.select(args)
    case = run.prepare(args, edit)
    assert case["draft_info"]["frames"] == 96
    assert not (tmp_path / "target.mp4").exists()
    jobs = []

    def worker(python, module, job, devices):
        assert devices == "3,5" and module == "bench.phycove_pe"
        assert "target.mp4" not in json.dumps(job)
        assert "transforms.json" not in json.dumps(job)
        jobs.append(job)
        for item in job["items"]:
            write_json(Path(item["output"]), dict(signature=item["signature"], scene="A gym.",
                       motion="The ball disappears." if item["draft"] else "An empty floor."))

    monkeypatch.setattr(run, "run_worker", worker)
    run.enhance(args, [case])
    run.enhance(args, [case])
    assert len(jobs) == 1
    assert [item["draft"] for item in jobs[0]["items"]] == [case["draft"], None]
    sent = []

    def service(req, timeout):
        if req.data:
            sent.append(json.loads(req.data))
            return io.BytesIO(b'{"id":"1"}')
        if req.full_url.endswith("/content"):
            return io.BytesIO((tmp_path / "source.mp4").read_bytes())
        return io.BytesIO(b'{"status":"completed"}')

    monkeypatch.setattr(run.h3, "urlopen", service)
    run.generate(args, [case])
    run.generate(args, [case])
    assert len(sent) == 3
    dual, text, source = sent
    assert "target.mp4" not in json.dumps(sent)
    assert [c["uri"] for c in dual["conditions"]] == [Path(case[k]).as_uri() for k in ("source", "draft")]
    assert text["conditions"] == source["conditions"] == dual["conditions"][:1]
    assert "<Video 2>" in dual["prompt"] and "<Video 2>" not in text["prompt"]
    assert "The ball disappears." in dual["prompt"] and "The ball disappears." in text["prompt"]
    assert "An empty floor." in source["prompt"]
    assert all("Remove the ball from frame 49." in r["prompt"] for r in sent)
    assert {r["seed"] for r in sent} == {42}
    assert run.video_path(args, case, "dual").is_file()
    args.steps += 1
    with pytest.raises(ValueError, match="Request changed"):
        run.generate(args, [case])
    args.pe_samples += 1
    with pytest.raises(ValueError, match="Stale prompt"):
        run.enhance(args, [case])
    Path(case["draft"]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="Inputs changed"):
        run.prepare(args, edit)


def test_external_draft_rejects_leakage_and_accepts_nonrigid(tmp_path):
    args = setup_case(tmp_path)
    edit, = run.select(args)
    args.draft_root = tmp_path / "drafts"
    edit["interaction_category"] = "rigid_fluid"
    dest = args.draft_root / "rebound/remove.mp4"
    dest.parent.mkdir(parents=True)
    dest.write_bytes((tmp_path / "source.mp4").read_bytes())
    with pytest.raises(ValueError, match="matches source"):
        run.prepare(args, edit)
    with video_writer(dest, 160, 90, 24) as write:
        for i in range(96):
            write(np.full((90, 160, 3), 80+i, np.uint8))
    edit["video_sha256"] = run.digest(dest)
    with pytest.raises(ValueError, match="matches source or target"):
        run.prepare(args, edit)
    edit["video_sha256"] = "other"
    case = run.prepare(args, edit)
    assert case["provenance"] == {"mode": "external"}
    assert case["draft"] == str(dest)


def test_misaligned_transforms(tmp_path):
    args = setup_case(tmp_path)
    edit, = run.select(args)
    path = tmp_path / "transforms.json"
    data = run.read(path)
    data["frames"][48]["time_sec"] = 3
    write_json(path, data)
    with pytest.raises(ValueError, match="time base"):
        run.prepare(args, edit)
