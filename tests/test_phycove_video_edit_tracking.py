import json
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import pytest

from code2image import runtime, segmentation
from code2image.video_edit.tracking import track


RED, BLUE = (220, 25, 35), (30, 40, 200)


def _frames(out, scenes):
    result = []
    for i, scene in enumerate(scenes):
        image = Image.new("RGB", (100, 60))
        for color, x in scene:
            image.paste(color, (x, 18, x + 10, 30))
        result.append(out / f"{i}.png")
        image.save(result[-1])
    return result


def _segment(i, image, boxes):
    # Blind to object IDs, returns the foreground with greatest prompt intersection.
    pixels = np.asarray(image)
    masks = [np.all(pixels == color, axis=-1) for color in (RED, BLUE)]
    for left, top, right, bottom in np.rint(boxes).astype(int):
        scores = [m[top:bottom, left:right].sum() for m in masks]
        yield masks[np.argmax(scores)] if max(scores) else np.zeros_like(masks[0])


def _item(name, key, x):
    return dict(id=name, keyframe=key, bbox_2d=[x * 10, 300, (x + 10) * 10, 500])


def test_late_entry_occlusion_and_stationary_neighbor(tmp_path):
    scenes = [[(BLUE, 30)] for _ in range(10)]
    for i in [2, 3, 4, 5, 8, 9]:
        scenes[i].append((RED, (i - 2) * 6))
    frames = _frames(tmp_path, scenes)
    inventory = dict(objects=[_item("cup", 4, 12), _item("bottle", 8, 30)])
    result = track(frames, inventory, tmp_path, _segment)
    cup, bottle = result["tracks"][::2], result["tracks"][1::2]
    assert [r["frame_index"] for r in cup] == list(range(10))
    assert [r["status"] for r in cup] == (
        ["out_of_view"] * 2 + ["visible"] * 4 + ["occluded"] * 2 + ["visible"] * 2)
    for i in [0, 1, 6, 7]:
        assert cup[i]["present"] is None and cup[i]["center_px"] is None
        assert cup[i]["confidence"] == 0 and cup[i]["mask_path"] is None
        assert not (tmp_path / "masks" / "cup" / f"{i:05}.png").exists()
    for i, row in enumerate(bottle):
        assert row["id"] == "bottle" and row["present"] is True
        # The cup covers the right four pixels of the stationary bottle at i=8.
        assert row["center_px"] == [33 if i == 8 else 35, 24]
    assert {r["frame_index"] for r in result["failures"]} == {0, 1, 6, 7}
    assert cup[8]["id"] == "cup" and cup[8]["center_px"] == [41, 24]
    for row in result["tracks"]:
        if row["status"] == "visible":
            assert Path(row["mask_path"]).parts[:2] == ("masks", row["id"])
            with Image.open(tmp_path / row["mask_path"]) as mask:
                assert mask.size == (100, 60)
                assert mask.mode == "L" and mask.getextrema() == (0, 255)
                assert list(mask.getbbox()) == row["bbox_px"]


def test_appearance_search_and_new_box_after_long_jump(tmp_path):
    scenes = [[(RED, x)] for x in [20, 26, 20, 84]]
    frames = _frames(tmp_path, scenes)
    obj = _item("star", 0, 20)
    obj["observations"] = [dict(frame_index=3, bbox_2d=[840, 300, 940, 500])]
    calls = []

    def segment(i, image, boxes):
        calls.append(i)
        return _segment(i, image, boxes)

    result = track(frames, dict(objects=[obj]), tmp_path, segment)
    assert calls.count(2) == 2
    assert [r["center_px"][0] for r in result["tracks"]] == [25, 31, 25, 89]


def test_similar_instances_cross_despite_reordered_candidates(tmp_path):
    # Equal-looking disks coincide at i=4. The first comes from the left.
    scenes = [[(RED, 20 + 5 * i), (RED, 60 - 5 * i)] for i in range(9)]
    frames = _frames(tmp_path, scenes)
    data = dict(objects=[_item("a", 0, 20), _item("b", 0, 60)])

    def segment(i, image, boxes):
        masks = []
        for box in boxes:
            x = min((x for color, x in scenes[i]), key=lambda x: abs(x - box[0]))
            mask = np.zeros((60, 100), dtype=bool)
            mask[18:30, x:x+10] = True
            masks.append(mask)
        return reversed(masks)

    rows = track(frames, data, tmp_path, segment)["tracks"]
    assert sum(row["status"] == "occluded" for row in rows[8:10]) == 1
    for row in rows:
        i = row["frame_index"]
        if i != 4:
            assert row["center_px"] == [25 + i * 5 if row["id"] == "a" else 65 - i * 5, 24]


def test_no_duplicate_mask_or_fabricated_presence_on_seed_failure(tmp_path):
    frames = _frames(tmp_path, [[(RED, 10)], [(RED, 12)]])
    data = dict(objects=[_item("a", 0, 10), _item("b", 0, 10)])
    result = track(frames, data, tmp_path, _segment)
    assert result["failures"] == [dict(id="b", frame_index=0, reason="seed not matched")]
    assert all(r["status"] == "unknown" and r["present"] is None
               for r in result["tracks"] if r["id"] == "b")


def test_seed_falls_back_to_other_observation(tmp_path):
    frames = _frames(tmp_path, [[(RED, 10)], [(RED, 12)]])
    item = _item("a", 0, 90)
    item["observations"] = [dict(frame_index=1, bbox_2d=[120, 300, 220, 500])]
    result = track(frames, dict(objects=[item]), tmp_path, _segment)
    assert result["failures"][0]["frame_index"] == 0
    assert [r["center_px"] for r in result["tracks"]] == [[15, 24], [17, 24]]


def test_cleaner_anchor_beats_fragmented_keyframe(tmp_path):
    frames = _frames(tmp_path, [[(RED, 20)], [(RED, 22)], [(RED, 24)]])
    item = _item("ball", 1, 10)
    item["bbox_2d"][2] = 320
    item["observations"] = [dict(frame_index=0, bbox_2d=[200, 300, 300, 500])]

    def segment(i, image, boxes):
        for box, mask in zip(boxes, _segment(i, image, boxes), strict=True):
            fragmented = box[2] - box[0] > 15
            if fragmented:
                mask = mask.copy()
                mask[20, 10] = True
            yield mask, .4 if fragmented else .95

    result = track(frames, dict(objects=[item]), tmp_path, segment)
    assert result["seed_frames"] == {"ball": 0}
    assert [r["center_px"] for r in result["tracks"]] == [[25, 24], [27, 24], [29, 24]]


def test_first_seen_prevents_association_to_earlier_lookalike(tmp_path):
    frames = _frames(tmp_path, [[(RED, 20)]] * 5)
    item = dict(_item("cup", 3, 20), first_seen=2)
    calls = []

    def segment(i, image, boxes):
        calls.append(i)
        return _segment(i, image, boxes)

    result = track(frames, dict(objects=[item]), tmp_path, segment)
    assert min(calls) == 2 and not result["failures"]
    assert all(r["status"] == "out_of_view" and r["present"] is None
               for r in result["tracks"][:2])
    assert all(r["status"] == "visible" for r in result["tracks"][2:])
    with pytest.raises(ValueError, match="frame index"):
        track(frames, dict(objects=[dict(item, first_seen=4)]), tmp_path, segment)


@pytest.mark.parametrize("color", [RED, BLUE])
def test_border_signature_guides_prompts_for_fast_partial_entry(tmp_path, color):
    frames = _frames(tmp_path, [[], [], []])
    image = Image.open(frames[1]).convert("RGB")
    image.paste(color, (8, 0, 18, 6))
    image.save(frames[1])
    image = Image.open(frames[2]).convert("RGB")
    image.paste(color, (70, 18, 80, 30))
    image.save(frames[2])
    obj = dict(_item("incoming", 2, 70), first_seen=1)
    result = track(frames, dict(objects=[obj]), tmp_path, _segment)
    assert [r["center_px"] for r in result["tracks"]] == [None, [13, 3], [75, 24]]
    assert result["tracks"][1]["bbox_px"] == [8, 0, 18, 6]


def test_reacquire_across_image_after_prolonged_absence(tmp_path):
    frames = _frames(tmp_path, [[(RED, 5)], [(RED, 0)]] + [[]] * 7 + [[(RED, 89)]])
    result = track(frames, dict(objects=[_item("a", 0, 5)]), tmp_path, _segment)
    assert all(r["mask_path"] is None for r in result["tracks"][2:9])
    assert result["tracks"][-1]["center_px"] == [94, 24]


def test_reprompt_elongated_object_after_rotation(tmp_path):
    frames = _frames(tmp_path, [[], []])
    regions = [(35, 12, 45, 48), (22, 25, 58, 35)]
    for path, region in zip(frames, regions):
        image = Image.new("RGB", (100, 60))
        image.paste(BLUE, region)
        image.save(path)

    def segment(i, image, boxes):
        for box, mask in zip(boxes, _segment(i, image, boxes), strict=True):
            yield np.zeros_like(mask) if i == 1 and box[2] - box[0] < 32 else mask

    obj = dict(id="bottle", keyframe=0, bbox_2d=[350, 200, 450, 800])
    result = track(frames, dict(objects=[obj]), tmp_path, segment)
    assert [tuple(r["bbox_px"]) for r in result["tracks"]] == regions


def test_distinct_initial_and_post_motion_anchors_recover_abrupt_change(tmp_path):
    # The opposite face comes into view on the other side of the image.
    frames = _frames(tmp_path, [[(RED, 8)]] * 8 + [[(BLUE, x)] for x in [69, 71, 73]])
    obj = _item("tile", 10, 73)
    obj["observations"] = [dict(frame_index=0, bbox_2d=[80, 300, 180, 500])]
    result = track(frames, dict(objects=[obj]), tmp_path, _segment)
    assert result["anchor_frames"] == {"tile": [0, 10]}
    assert [r["center_px"][0] for r in result["tracks"]] == [13] * 8 + [74, 76, 78]
    assert not result["failures"]


def test_static_lookalike_is_not_a_moving_foreground_detection(tmp_path):
    scenes = [[(RED, 10), (RED, 30)], [(RED, 16), (RED, 30)], [(RED, 30)]]
    frames = _frames(tmp_path, scenes)

    def segment(i, image, boxes):
        for _ in boxes:
            # On the last frame the segmenter only finds the wall decoration.
            x = scenes[i][0][1]
            mask = np.zeros((60, 100), dtype=bool)
            mask[18:30, x:x+10] = True
            yield mask, .90

    result = track(frames, dict(objects=[_item("disk", 0, 10)]), tmp_path, segment)
    assert [r["status"] for r in result["tracks"]] == ["visible", "visible", "unknown"]
    assert result["tracks"][-1]["mask_path"] is None


@pytest.mark.parametrize("name", ["../cup", "bad__id", "2ball", "cup", "A" * 49])
def test_untrusted_ids_cannot_choose_mask_paths(tmp_path, name):
    frames = _frames(tmp_path, [[]])
    with pytest.raises(ValueError, match="ID"):
        track(frames, dict(objects=[_item("cup", 0, 0), _item(name, 0, 0)]), tmp_path, _segment)
    assert not (tmp_path / "masks").exists()


@pytest.mark.gpu
def test_sam3_gpu_bidirectional_worker(tmp_path):
    devices = os.getenv("SAM3_TEST_GPU")
    if not devices:
        pytest.skip("Set SAM3_TEST_GPU to run the local SAM 3 worker")
    model = Path(os.getenv("SAM3_MODEL", str(segmentation.DEFAULT_SAM3)))
    assert model.is_dir(), "Set SAM3_MODEL to a local checkpoint"
    python = os.getenv("SAM3_PYTHON") or segmentation.default_python(devices)
    frames = []
    for i, x in enumerate((150, 160, 170)):
        frame = Image.new("RGB", (320, 180), "#dadada")
        ImageDraw.Draw(frame).ellipse((x - 32, 58, x + 32, 122), fill=RED)
        frames.append(tmp_path / f"{i}.png")
        frame.save(frames[-1])
    obj = dict(id="disk", keyframe=1, bbox_2d=[400, 320, 600, 680])
    job = dict(frames=frames, inventory=dict(objects=[obj]), model=model,
               device="cuda", seed=42, out=tmp_path)
    runtime.run_worker(python, "video_edit.tracking", job, devices)
    data = json.loads((tmp_path / "tracks.json").read_text())
    assert len(data["tracks"]) == 3
    for i, row in enumerate(data["tracks"]):
        assert row["status"] == "visible" and row["id"] == "disk"
        assert row["center_px"] == pytest.approx([150 + 10 * i, 90], abs=5)
        with Image.open(tmp_path / row["mask_path"]) as mask:
            assert mask.size == (320, 180) and mask.getpixel((160, 90)) == 255


def test_containment_at_entry_is_not_a_second_body():
    from code2image.video_edit.tracking import _Mask, _reject_merged

    def square(x, size):
        return _Mask(np.array([x, 0, x + size, size]), np.ones((size, size), bool),
                     size * size, np.zeros(512), 1., 1.)

    incoming, merged = square(2, 5), square(0, 12)
    assert incoming.overlap(merged) < .2
    assert incoming.overlap(merged, containment=True) == 1
    group = dict(new=(incoming, .85), old=(merged, .72), neighbor=(square(12, 8), .6),
                 background=(square(0, 40), .7))
    assert _reject_merged(group, ["new"]) == ["old"]
    assert _reject_merged(group, []) == []
