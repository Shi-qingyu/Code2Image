"""Exercise the scheduler, model boundaries and cache without any model weights."""

from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

from PIL import Image
import pytest

from code2image import runtime
from code2image.video_edit import dataset, evidence, gpt_tasks, pipeline
from code2image.video_edit.__main__ import main, options
from code2image.video_edit.cache import read

INVENTORY = dict(objects=[
    dict(id="ball", appearance="striped orb", motion="still", keyframe=0, bbox_2d=[5, 5, 95, 95]),
    dict(id="floor", appearance="gray surface", motion="still", keyframe=0, bbox_2d=[0, 400, 1000, 990])
])
PLAN = dict(objects=[
    dict(id="ball", role="free", dynamic=True, shape="sphere", resting_on="floor",
         contact_candidates=["floor"], material_candidates=["rubber", "plastic"],
         evidence_frames=[0, 95], confidence=0.8, evidence="Mobile shape without attachment"),
    dict(id="floor", role="fixed", dynamic=False, shape="plane", resting_on=None,
         contact_candidates=[], material_candidates=["unknown"],
         evidence_frames=[0], confidence=0.9, evidence="Continuous horizontal surface")
], contact_chain=[], open_questions=["Is there an unseen constraint?"])


@pytest.fixture
def pilot(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    clip = data / "secret_name.mp4"
    clip.write_bytes(b"dummy clip")
    manifest = dict(
        sources=[dict(scene="secret_scene", video=clip.name, description="classified")],
        edits=[dict(scene="secret_scene", case_id=f"hidden_{i}", source_video=clip.name,
                    prompts=dict(quantitative=dict(en=f"edit {i} ball")),
                    edit_dsl="classified", ground_truth="forbidden", edited_video="forbidden",
                    physics_diff="classified", object_id="secret_true_id") for i in (1, 2)])
    mpath = data / "benchmark_manifest.json"
    runtime.write_json(mpath, manifest)
    original = Path.open

    def guard(self, *a, **kw):
        assert "forbidden" not in str(self), "attempt to access hidden data"
        return original(self, *a, **kw)

    monkeypatch.setattr(Path, "open", guard)
    monkeypatch.setenv("CODEX_API", "mock-secret-key")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    base = tmp_path / "run"
    cmd = ["run", "--data", str(data), "--out", str(base), "--gpt-model", "test-deployment",
           "--case", "secret_scene/hidden_1", "--case", "secret_scene/hidden_2"]
    root = base / "predicted/simulation"
    state = SimpleNamespace(cmd=cmd, cli=lambda *extra: main(cmd + list(extra)),
                            root=root, src=root / "sources/secret_scene", calls=[], requests=[],
                            manifest=manifest, mpath=mpath, replies=[], client=[], source=clip)

    def prepare(path, out):
        assert path == clip
        state.calls.append("prepare")
        (out / "frames").mkdir()
        for i in range(96):
            Image.new("RGB", (32, 18)).save(out / f"frames/{i:05d}.png")
        runtime.write_json(out / "frames.json",
                           dict(indices=[0, 95], width=32, height=18, fps=24, frames=[{}] * 96,
                                private_name="classified"))

    def worker(python, module, job, devices):
        assert all(x not in str(job) for x in ("classified", "secret_scene", "hidden_", "secret_name"))
        out = job["out"]
        if module == "video_edit.planning":
            if job["inventory"] is None or job.get("review"):
                state.calls.append("observe")
                runtime.write_json(out / "inventory.json", INVENTORY)
            for name, instruction in job["instructions"].items():
                state.calls.append(instruction)
                runtime.write_json(out / f"{name}.json",
                                   dict(candidate_ids=["ball"], mention="ball", time_text=""))
        else:
            assert module == "video_edit.tracking" and "edit " not in str(job)
            state.calls.append("track")
            rows = []
            for obj in job["inventory"]["objects"]:
                folder = out / "masks" / obj["id"]
                folder.mkdir(parents=True)
                for i in range(96):
                    mask = folder / f"{i:05d}.png"
                    Image.new("L", (32, 18), getattr(state, "mask_color", 255)).save(mask)
                    rows.append(dict(id=obj["id"], frame_index=i, center_px=[1, 1], bbox_px=[0, 0, 2, 2],
                                     status="visible", mask_path=mask.relative_to(out).as_posix(),
                                     confidence=0.9, internal_path="classified"))
            runtime.write_json(out / "tracks.json", dict(tracks=rows, metadata="classified"))

    class GPT:
        def __init__(self, **kwargs):
            state.client.append(kwargs)

        def complete(self, instructions, prompt, *, image):
            assert image.name == "evidence.jpg" and image.is_file()
            assert all(x not in (instructions + prompt + str(image))
                       for x in ("edit 1", "edit 2", "classified", "hidden_", "secret_", "forbidden",
                                 "mock-secret-key", "mask_path", "instruction", "intent.json"))
            state.requests.append(prompt)
            reply = state.replies.pop(0) if state.replies else PLAN
            if isinstance(reply, Exception):
                raise reply
            return json.dumps(reply), {}

    monkeypatch.setattr(evidence, "prepare", prepare)
    monkeypatch.setattr(evidence, "overlay", lambda *args: args[-1].write_bytes(b"video"))
    monkeypatch.setattr(runtime, "run_worker", worker)
    monkeypatch.setattr(gpt_tasks.gpt, "Client", GPT)
    return state


def test_shared_scene_isolation_cache_and_retarget(pilot):
    p = pilot
    assert p.cli("--dry-run") == 0
    assert not p.calls and not p.client and not p.root.exists()
    assert p.cli("--stop-after", "track") == 0
    assert p.calls == ["prepare", "observe", "edit 1 ball", "edit 2 ball", "track"]
    assert not p.requests
    assert p.cli("--start-at", "scene", "--resume") == 0
    assert p.cli("--resume") == 0
    assert len(p.requests) == 1
    assert p.client[0]["key_env"] == "CODEX_API" and p.client[0]["effort"] == "medium"
    assert read(p.src / "scene_plan.json")["objects"][0]["dynamic"] is True
    assert len(list(p.root.glob("cases/*/*/intent.json"))) == 2
    assert "mock-secret-key" not in (p.root / "manifest.jsonl").read_text()
    p.manifest["edits"][0]["prompts"]["quantitative"]["en"] = "other ball"
    runtime.write_json(p.mpath, p.manifest)
    assert p.cli() == 0
    assert p.calls[-1] == "other ball" and p.calls.count("track") == 1 and len(p.requests) == 1
    assert p.cli("--gpt-effort", "high") == 0
    assert len(p.requests) == 2 and p.calls.count("observe") == 1


def test_missing_mask_and_source_change(pilot):
    p = pilot
    assert p.cli() == 0
    (p.src / "masks/ball/00031.png").unlink()
    assert p.cli("--start-at", "scene") == 1
    assert len(p.requests) == 1
    assert p.cli("--resume") == 0 and p.calls.count("track") == 2
    p.source.write_bytes(b"changed")
    assert p.cli("--resume") == 0
    assert p.calls.count("observe") == 2 and len(p.requests) == 2


def test_repair_and_supplement_are_separate(pilot):
    p = pilot
    p.replies = [dict(objects=PLAN["objects"][:1]),
                 dict(review=dict(frames=[7, 8], objects=["unclear item"])), PLAN]
    assert p.cli("--repairs", "1", "--reviews", "1") == 0
    assert len(p.requests) == 3 and "Missing definitions" in p.requests[1]
    assert json.loads(p.requests[2])["indices"] == [7, 8]
    assert p.calls.count("observe") == 2 and p.calls.count("track") == 2
    assert len(list(p.src.glob("attempts/scene/*/00?.json"))) == 3


def test_anchored_addition_retracks_and_refreshes_intents_without_review(pilot):
    p = pilot
    added = dict(id="curtain", appearance="black hanging strips", motion="opens",
                 keyframe=0, bbox_2d=[360, 520, 450, 670])
    plan = deepcopy(PLAN)
    plan["objects"].append(dict(plan["objects"][0], id="curtain", shape="mesh",
                                evidence="strips lift as the ball passes"))
    p.replies = [dict(plan, additions=[added])]
    assert p.cli("--reviews", "0") == 0
    assert p.calls.count("track") == 2 and p.calls.count("observe") == 1
    assert p.calls.count("edit 1 ball") == p.calls.count("edit 2 ball") == 2
    assert read(p.src / "inventory.json")["objects"][-1]["id"] == "curtain"
    assert (p.src / "masks/curtain/00095.png").is_file()
    assert read(p.src / "scene_plan.json")["objects"][-1]["id"] == "curtain"
    calls = p.calls.copy()
    assert p.cli("--reviews", "0") == 0
    assert p.calls == calls and len(p.requests) == 1


def test_contents_require_independent_grounded_id():
    inv = deepcopy(INVENTORY)
    inv["objects"][0].update(id="cup", appearance="White mug filled with clear liquid.")
    plan = deepcopy(PLAN)
    plan["objects"][0].update(id="cup", shape="mesh", simulation_material="rigid")
    with pytest.raises(ValueError, match="register the liquid"):
        gpt_tasks.parse_plan(plan, inv, [0, 95])
    plan["objects"].append(dict(plan["objects"][0], id="water", resting_on=None,
        simulation_material="liquid", fill=dict(container="cup", section="round", fraction=.9)))
    water = dict(id="water", appearance="clear surface", motion="splashes",
                 keyframe=0, bbox_2d=[12, 6, 75, 25])
    plan["additions"] = [water]
    assert gpt_tasks.parse_plan(plan, inv, [0, 95]) == plan
    for invalid in (dict(id="cup"), dict(id="../water"), dict(keyframe=3),
                    dict(bbox_2d=[0, 0, 0, 10]), dict(observations=[])):
        with pytest.raises(ValueError):
            gpt_tasks.parse_plan(dict(plan, additions=[dict(water, **invalid)]), inv, [0, 95])


@pytest.mark.parametrize("response", [RuntimeError("service unavailable"), dict(objects=[]),
                                      dict(review=dict(frames=[3], objects=[]))])
def test_gpt_failure_closed(pilot, response):
    p = pilot
    p.replies = [response]
    assert p.cli("--repairs", "0", "--reviews", "0") == 1
    assert len(p.requests) == 1 and p.calls.count("observe") == 1
    assert not (p.src / "scene_plan.json").exists()
    assert json.loads((p.root / "manifest.jsonl").read_text().splitlines()[-1])["status"] == "failed"


@pytest.mark.parametrize("error", ["cycle", "dangling", "self", "duplicate", "static", "bounds",
                                   "contact", "confidence", "material"])
def test_plan_validation(error):
    plan = deepcopy(PLAN)
    ball, floor = plan["objects"]
    if error == "cycle":
        floor.update(shape="box", resting_on="ball")
    elif error == "dangling":
        ball["resting_on"] = "missing"
    elif error == "self":
        ball["contact_candidates"] = ["ball"]
    elif error == "duplicate":
        plan["objects"].append(ball)
    elif error == "static":
        ball.update(role="fixed", dynamic=False)
    elif error == "bounds":
        floor["evidence_frames"] = [96]
    elif error == "contact":
        plan["contact_chain"] = [dict(pair=["ball", "missing"])]
    elif error == "confidence":
        ball["confidence"] = float("nan")
    else:
        ball["mass"] = 0.5
    with pytest.raises(ValueError):
        gpt_tasks.parse_plan(plan, INVENTORY)


def test_real_root_and_worker_environment(pilot, monkeypatch):
    root = pilot.mpath.parent
    (root / "real").mkdir()
    runtime.write_json(root / "real" / pilot.mpath.name, pilot.manifest)
    cases, counts = dataset.select(root, "real", ["secret_scene/hidden_1"])
    assert counts == dict(sources=1, edits=2)
    assert cases[0].source == root / "real/secret_name.mp4"
    assert "CODEX_API" not in runtime.worker_environment("python", "0")
    monkeypatch.setenv("GPT_MODEL", "deployed")
    assert options(["run"]).gpt_model == "deployed"


def test_detect_border_entry():
    assert pipeline._entry([dict(frame_index=50, motion=0.4, border_motion=0.32)]) == 50
    assert pipeline._entry([dict(frame_index=10, motion=0.4, border_motion=0.01)]) is None


def test_motion_discontinuities_in_planner_evidence():
    tracks = {"tracks": [dict(frame_index=i, id="ball", status="visible", center_px=[abs(i - 33) * 8, 30])
                          for i in range(96)]}
    info = dict(width=1280, height=720, indices=[0, 95])
    assert gpt_tasks._keyframes(info, INVENTORY, tracks) == [0, 32, 33, 34, 95]


def test_missing_client_config_never_loads_worker_after_tracking(pilot, monkeypatch):
    p = pilot
    assert p.cli("--stop-after", "track") == 0
    calls = p.calls.copy()
    assert p.cli("--gpt-model", "", "--start-at", "scene") == 1
    assert p.calls == calls and not p.client
    assert not (p.src / "scene_plan.json").exists()
    assert next(p.src.glob("attempts/scene/*/evidence.jpg")).is_file()


def test_codex_transport_uses_dedicated_key_and_worker_cannot_read_it(monkeypatch):
    from io import BytesIO

    monkeypatch.setenv("OPENAI_API_KEY", "wrong-client-key")
    monkeypatch.setenv("CODEX_API", "test-dedicated-key")
    requests = []

    def send(request, timeout):
        requests.append(request)
        return BytesIO(b'{"output":[{"type":"message","content":[{"type":"output_text","text":"ok"}]}]}')

    monkeypatch.setattr(gpt_tasks.gpt, "build_opener", lambda *args: SimpleNamespace(open=send))
    client = gpt_tasks.make_client(options(["run", "--gpt-model", "deployment",
                                           "--gpt-base-url", "https://service.invalid/v1"]))
    assert client.complete("scene", "source evidence")[0] == "ok"
    req, = requests
    assert req.get_header("Authorization") == "Bearer test-dedicated-key"
    assert b"test-dedicated-key" not in req.data
    assert "test-dedicated-key" not in repr(vars(client))
    assert json.loads(req.data)["reasoning"] == {"effort": "medium"}
    env = runtime.worker_environment("python", "0")
    assert "CODEX_API" not in env and "OPENAI_API_KEY" not in env


def test_one_missing_source_does_not_block_other_sources(pilot):
    p = pilot
    p.manifest["sources"].append(dict(scene="missing", video="absent.mp4"))
    p.manifest["edits"].append(dict(scene="missing", case_id="edit",
                                    prompts=dict(quantitative=dict(en="missing"))))
    runtime.write_json(p.mpath, p.manifest)
    assert main(["run", "--case", "missing/edit", *p.cmd[1:]]) == 1
    assert len(p.requests) == 1 and (p.src / "scene_plan.json").is_file()
    rows = [json.loads(line) for line in (p.root / "manifest.jsonl").read_text().splitlines()]
    assert rows[0]["status"] == "missing" and rows[-1]["status"] == "complete"

def test_new_contours_with_unchanged_centers_require_fresh_plan(pilot):
    p = pilot
    assert p.cli() == 0
    p.mask_color = 0
    (p.src / "masks/ball/00031.png").unlink()
    assert p.cli() == 0
    assert len(p.requests) == 2 and p.calls.count("observe") == 1
