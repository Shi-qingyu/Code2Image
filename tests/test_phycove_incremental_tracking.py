"""Exercise added-object tracking and worker reuse without CUDA or checkpoints."""

from contextlib import nullcontext
import json
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from code2image.runtime import write_json
from code2image.video_edit import tracking


def _item(name, x):
    return dict(id=name, keyframe=0, bbox_2d=[x * 10, 300, (x + 10) * 10, 500])


def _segment(i, frame, boxes):
    for x, y, r, b in np.rint(boxes).astype(int):
        mask = np.zeros(frame.size[::-1], dtype=bool)
        mask[y:b, x:r] = True
        yield mask


def _scene(root):
    frames = [root / f"{i}.png" for i in range(3)]
    for path in frames:
        Image.new("RGB", (100, 60), "skyblue").save(path)
    source = root / "previous"
    old = _item("crate", 10)
    prior = tracking.track(frames, dict(objects=[old]), source, _segment)
    write_json(source / "tracks.json", prior)
    return frames, source, old, prior


def test_additions_only_segment_new_ids_and_preserve_old_metadata(tmp_path):
    frames, previous, old, prior = _scene(tmp_path)
    prior["failures"].append(dict(id="crate", frame_index=1, reason="seed not matched"))
    prior["tracks"][1].update(status="occluded", confidence=0., bbox_px=None, center_px=None,
                               mask_path=None, present=None)
    write_json(previous / "tracks.json", prior)
    before = {p: p.read_bytes() for p in previous.rglob("*") if p.is_file()}
    calls = []

    def segment(i, image, boxes):
        calls.extend(boxes)
        return _segment(i, image, boxes)

    out = tmp_path / "extended"
    objects = [old, _item("stand", 54), _item("rod", 80)]
    result = tracking.track(frames, dict(objects=objects), out, segment,
                            previous=previous, added_ids=["rod", "stand"])
    assert {box[0] for box in calls} == {54, 80}
    assert result["tracks"][::3] == prior["tracks"]
    assert [r["id"] for r in result["tracks"]] == ["crate", "stand", "rod"] * 3
    assert result["seed_frames"] == {o["id"]: 0 for o in objects}
    assert result["anchor_frames"] == {o["id"]: [0] for o in objects}
    assert result["failures"] == prior["failures"]
    assert not (out / "masks/crate/00001.png").exists()
    assert (out / "masks/crate/00002.png").read_bytes() == before[previous / "masks/crate/00002.png"]
    assert before == {p: p.read_bytes() for p in previous.rglob("*") if p.is_file()}


@pytest.mark.parametrize("problem", ["missing", "row", "invalid_path", "size", "truncated", "entry"])
def test_ineligible_priors_fall_back_to_joint_pass(tmp_path, problem):
    frames, previous, old, prior = _scene(tmp_path)
    path = previous / "masks/crate/00002.png"
    added = _item("rod", 70)
    if problem == "missing":
        path.unlink()
    elif problem == "row":
        prior["tracks"].append(prior["tracks"][0])
    elif problem == "invalid_path":
        prior["tracks"][2]["mask_path"] = "../0.png"
    elif problem == "size":
        Image.new("L", (1, 1), 255).save(path)
    elif problem == "truncated":
        path.write_bytes(b"partial")
    elif problem == "entry":
        added.update(first_seen=1, keyframe=1)
    write_json(previous / "tracks.json", prior)
    obj = dict(objects=[old, added])
    seen = []

    def segment(i, image, boxes):
        seen.extend(box[0] for box in boxes)
        return _segment(i, image, boxes)

    result = tracking.track(frames, obj, tmp_path / "extended", segment,
                            previous=previous, added_ids=["rod"])
    assert 10 in seen
    if problem == "entry":
        assert seen[0] == 10
    assert result == tracking.track(frames, obj, tmp_path / "full", _segment)


def test_shared_mask_forces_joint_assignment_and_no_stale_files(tmp_path):
    frames, previous, old, _ = _scene(tmp_path)
    out = tmp_path / "extended"
    data = dict(objects=[old, _item("alias", 10)])
    result = tracking.track(frames, data, out, _segment, previous=previous, added_ids=["alias"])
    assert result == tracking.track(frames, data, tmp_path / "full", _segment)
    assert all(r["status"] == "unknown" for r in result["tracks"][1::2])
    assert not list((out / "masks/alias").iterdir())


def test_same_network_uses_fresh_embeddings_on_each_job(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        manual_seed=lambda seed: None, set_num_threads=lambda n: None, inference_mode=nullcontext))
    loaded, wrappers = [], []

    def load(model, device):
        loaded.append(model)
        return "processor", object(), device

    def segment(self, i, image, boxes):
        if self.index != i:
            self.index = i
            self.features = image.getpixel((0, 0))
        assert self.features == image.getpixel((0, 0))
        wrappers.append(self)
        return _segment(i, image, boxes)

    monkeypatch.setattr(tracking.segmentation, "load_tracker", load)
    monkeypatch.setattr(tracking._SAM3, "__call__", segment)
    job = dict(model="test", seed=42, device="cpu", inventory=dict(objects=[_item("a", 10)]))
    model = tracking.load_model(job)
    for color in ("red", "blue"):
        frame, out = tmp_path / f"{color}.png", tmp_path / color
        Image.new("RGB", (100, 60), color).save(frame)
        tracking.run(dict(job, out=out, frames=[frame]), model=model)
        assert json.loads((out / "tracks.json").read_text())["tracks"][0]["status"] == "visible"
    assert loaded == ["test"]
    assert wrappers[0] is not wrappers[1]
    assert wrappers[0].tracker is wrappers[1].tracker
