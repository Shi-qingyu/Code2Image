"""Check evidence requirements and immutable reconstruction inputs for ID-switch repair."""

import sys
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from code2image.runtime import write_json
from code2image.video_edit import focused_tracks
from code2image.video_edit.cache import read


def _fixture(source, *, anchored=True, returns=True, shared_name=None):
    source.mkdir()
    (source / "frames").mkdir()
    names = ["veil", "parcel", "housing"]
    if shared_name:
        names.append(shared_name)
    actors = names[1:2] + names[3:]
    inventory = [
        dict(
            id=k,
            keyframe=0 if k not in actors else 8,
            appearance="a hanging curtain" if k == "veil" and anchored else "an object",
        )
        for k in names
    ]
    plan = [
        dict(id=k, dynamic=k != "housing", contact_candidates=actors if k == "veil" else [])
        for k in names
    ]
    write_json(source / "inventory.json", dict(objects=inventory))
    write_json(source / "scene_plan.json", dict(objects=plan))
    rows = []
    for i in range(14):
        image = np.full((36, 64, 3), 200, dtype=np.uint8)
        if returns or i < 4:
            image[10:24, 5:17] = 15
        image[7:10, 5:17] = [255, 255, 0]
        x = min(48, 6 + 3 * max(0, i - 1))
        image[12:22, x : x + 12] = [200, 50, 0] if i > 2 else 15
        Image.fromarray(image).save(source / f"frames/{i:05d}.png")
        for name in names:
            box = None
            if name == "veil":
                if i <= 2:
                    box = [5, 10, 17, 24]
                elif i == 3:
                    # A merged segmentation reaches into the machine's trim.
                    box = [5, 7, x + 12, 24]
                elif i != 8:
                    box = [x, 12, x + 12, 22]
            elif name in actors and i in (2, 3, 8):
                box = [x, 12, x + 12, 22]
            elif name == "housing":
                box = [0, 0, 18, 28]
            row = dict(
                frame_index=i,
                id=name,
                status="unknown",
                confidence=0.0,
                bbox_px=None,
                center_px=None,
                mask_path=None,
                present=None,
            )
            if box:
                path = f"masks/{name}/{i:05d}.png"
                (source / path).parent.mkdir(parents=True, exist_ok=True)
                x1, y1, x2, y2 = box
                m = Image.new("L", (64, 36))
                m.paste(255, tuple(box))
                m.save(source / path)
                row.update(
                    status="visible",
                    bbox_px=box,
                    center_px=[(x1 + x2) / 2, (y1 + y2) / 2],
                    confidence=0.91,
                    mask_path=path,
                    present=True,
                )
            rows.append(row)
    write_json(source / "tracks.json", dict(tracks=rows, seed_frames=dict(veil=0, parcel=8)))


def test_repair_retains_anchor_and_reassigns_only_connected_masks(tmp_path):
    source, out = tmp_path / "input", tmp_path / "output"
    _fixture(source)
    assert focused_tracks.candidates(source) == [("veil", "parcel")]
    before = (source / "tracks.json").read_bytes()
    report = focused_tracks.repair(source, out)
    assert report == read(out / "report.json")
    assert report["focused_keyframes"] == {"parcel": 8, "veil": 0}
    (review,) = report["repairs"]
    assert 8 in review["reliable_frames"] and 13 in review["reassigned_frames"]
    assert review["occluded_frames"] == [2, 3]
    assert (source / "tracks.json").read_bytes() == before
    assert not (source / "masks/parcel/00013.png").exists()
    assert (out / "masks/parcel/00013.png").read_bytes() == (
        source / "masks/veil/00013.png"
    ).read_bytes()
    assert (out / "masks/housing/00013.png").read_bytes() == (
        source / "masks/housing/00013.png"
    ).read_bytes()
    raw = read(out / "tracks.json")
    assert raw["focused_keyframes"] == report["focused_keyframes"]
    rows = {(r["id"], r["frame_index"]): r for r in raw["tracks"]}
    assert rows["veil", 13]["bbox_px"] == rows["veil", 0]["bbox_px"]
    assert rows["parcel", 2]["status"] == "occluded"
    assert rows["parcel", 2]["mask_path"] is None
    assert rows["parcel", 8]["bbox_px"] == [27, 12, 39, 22]
    with Image.open(out / "erase/parcel/00003.png") as image:
        # Clear only the protruding part. Protect the yellow trim and the anchor.
        assert image.getpixel((20, 15)) == 255
        assert image.getpixel((20, 8)) == image.getpixel((10, 15)) == 0
    with pytest.raises(ValueError, match="fresh output"):
        focused_tracks.repair(source, source)


@pytest.mark.parametrize(
    "kwargs", [dict(anchored=False), dict(returns=False), dict(shared_name="other")]
)
def test_no_repair_without_attachment_reappearance_and_unique_owner(tmp_path, kwargs):
    source = tmp_path / "input"
    _fixture(source, **kwargs)
    assert not focused_tracks.candidates(source)


def test_distant_gap_without_continuous_evidence_is_not_interpolated(tmp_path):
    source, out = tmp_path / "input", tmp_path / "output"
    _fixture(source)
    raw = read(source / "tracks.json")
    for r in raw["tracks"]:
        if r["id"] == "veil" and r["frame_index"] == 12:
            r.update(status="unknown", bbox_px=None, center_px=None, confidence=0.0, mask_path=None)
    write_json(source / "tracks.json", raw)
    (repair,) = focused_tracks.repair(source, out)["repairs"]
    assert 11 in repair["reliable_frames"]
    assert 12 not in repair["reliable_frames"] and 13 not in repair["reassigned_frames"]


@pytest.mark.parametrize("focused", [True, False])
def test_asset_worker_uses_clear_seed_only_for_focused_review(tmp_path, monkeypatch, focused):
    from code2image.video_edit import assets

    source, out = tmp_path / "input", tmp_path / "review"
    _fixture(source)
    focused_tracks.repair(source, out)
    plan = read(source / "scene_plan.json")
    for obj in plan["objects"]:
        obj.update(shape="mesh", material_candidates=["cloth"], simulation_material="elastic")
    write_json(source / "scene_plan.json", plan)
    write_json(source / "frames.json", dict(width=64, height=36, frames=[{}] * 14))
    mock = SimpleNamespace(_observe=None, _register=None, _export=None)
    monkeypatch.setitem(sys.modules, "code2image.genesis_reconstruction", mock)
    seen = []

    def observe(root, obj, tracks, size):
        seen.append((obj["id"], root))
        return 0

    def stop(*args):
        raise StopIteration

    monkeypatch.setattr(assets, "_keyframe", observe)
    monkeypatch.setattr(assets, "_plate", stop)
    with pytest.raises(StopIteration):
        assets.reconstruct(
            dict(focused=focused, source=source, out=tmp_path / "work", tracks_source=out, width=64)
        )
    if focused:
        assert seen == [("housing", out)]
    else:
        assert seen == [("veil", source), ("parcel", source), ("housing", source)]
