import json

import numpy as np
import pytest
from PIL import Image

from code2image.focused_plate import FocusedPlate


def _write(root, i, image, **masks):
    for folder, pixels in [
        (root / "frames", image),
        *[(root / "masks" / k, v) for k, v in masks.items()],
    ]:
        folder.mkdir(parents=True, exist_ok=True)
        Image.fromarray(pixels).save(folder / f"{i:05d}.png")


def test_temporal_fill_is_local_and_preserves_moving_neighbors(tmp_path):
    # These two movers exchange positions. Their combined footprint can
    # only be recovered from the first and last frames.
    for i in range(5):
        rgb = np.full((41, 17, 3), (10 + i, 20, 30), np.uint8)
        rgb[4, 5 + i] = (255, 255, 0)
        a = np.zeros(rgb.shape[:2], np.uint8)
        b = np.zeros_like(a)
        if i in (1, 2, 3):
            a[30:34, 4:7] = b[30:34, 7:10] = 255
            rgb[a > 0] = (255, 0, 0)
            rgb[b > 0] = (0, 255, 0)
            if i == 2:
                a, b = b, a
            _write(tmp_path, i, rgb, a=a, b=b)
        else:
            _write(tmp_path, i, rgb)

    plate = FocusedPlate(tmp_path, {"b", "a"}, 17, 41)
    assert len(plate) == plate.frame_count == 5
    assert plate.metrics["temporal_pixels"] == 4 * 6 * 3
    assert plate.metrics["inpaint_pixels"] == 0
    assert plate.original(1)[31, 4].tolist() == [255, 0, 0]
    for i, donor in enumerate([0, 0, 0, 4, 4]):
        out = plate.frame(i)
        assert out.dtype == np.uint8
        assert (out[30:34, 4:10] == [10 + donor, 20, 30]).all()
        assert out[4, 5 + i].tolist() == [255, 255, 0]
        assert out[2, 2].tolist() == [10 + i, 20, 30]
        out[:] = 0
        assert plate.frame(i).any()


def test_spatial_fill_uses_frame_colors_and_ignores_static_object(tmp_path):
    for i in range(3):
        rgb = np.full((13, 17, 3), (10 + i, 20, 30), np.uint8)
        mask = np.zeros(rgb.shape[:2], np.uint8)
        mask[3:, 7:] = 255
        rgb[mask > 0] = (255, 0, 0)
        _write(tmp_path, i, rgb, static=mask)
    plate = FocusedPlate(tmp_path, ["static"], 17, 13)
    assert plate.metrics["inpaint_pixels"] == 300
    assert plate.metrics["temporal_pixels"] == 0
    for i in range(3):
        assert (plate.frame(i) == [10 + i, 20, 30]).all()


def test_unreliable_and_occluded_frames_are_not_donors(tmp_path):
    rows = []
    for i, status in enumerate(["unknown", "visible", "occluded", "out_of_view"]):
        rgb = np.full((11, 13, 3), (i, 2, 3), np.uint8)
        mask = np.full(rgb.shape[:2], 255, dtype=np.uint8)
        # Stale files for invisible tracks must be ignored.
        _write(tmp_path, i, rgb, ball=mask)
        rows.append({"id": "ball", "frame_index": i, "status": status})
    (tmp_path / "tracks.json").write_text(json.dumps({"tracks": rows}))
    plate = FocusedPlate(tmp_path, ["ball"], 13, 11)
    assert [plate.frame(i)[0, 0, 0] for i in range(4)] == [0, 3, 2, 3]
    assert plate.metrics["removed_pixels"] == 11 * 13


def test_mask_edges_and_resize(tmp_path):
    rgb = np.full((240, 320, 3), (1, 10, 100), np.uint8)
    rgb[98:142, 78:122] = (255, 0, 0)
    mask = np.zeros(rgb.shape[:2], np.uint8)
    mask[100:140, 80:120] = 255
    _write(tmp_path, 0, rgb, toy=mask)
    plate = FocusedPlate(tmp_path, ["toy"], 160, 120)
    assert plate.frame(0).shape == (120, 160, 3)
    assert (plate.frame(0) == [1, 10, 100]).all()


def test_shadow_band_preserves_an_adjacent_colored_object(tmp_path):
    clean = np.full((200, 240, 3), [120, 100, 80], np.uint8)
    _write(tmp_path, 0, clean)
    ball = np.zeros(clean.shape[:2], np.uint8)
    ball[40:60, 40:60] = 255
    scene = clean.copy()
    scene[ball > 0] = [255, 50, 0]
    scene[60:70, 44:52] = [72, 60, 48]
    scene[65:69, 55:60] = [24, 100, 42]
    _write(tmp_path, 1, scene, ball=ball)
    plate = FocusedPlate(tmp_path, ["ball"], 240, 200)
    assert plate.frame(1)[68, 47].tolist() == [120, 100, 80]
    assert plate.frame(1)[67, 56].tolist() == [24, 100, 42]


def test_passthrough_and_input_validation(tmp_path):
    rgb = np.full((7, 11, 3), (111, 90, 0), np.uint8)
    _write(
        tmp_path,
        0,
        rgb,
        bad=np.zeros((10, 7), np.uint8),
        full=np.full((7, 11), 255, np.uint8),
    )
    plate = FocusedPlate(tmp_path, [], 11, 7)
    assert np.array_equal(plate.frame(0), rgb)
    assert not plate.metrics["removed_pixels"]
    with pytest.raises(IndexError):
        plate.frame(-1)
    with pytest.raises(IndexError):
        plate.frame(1)
    with pytest.raises(ValueError, match="Invalid source object"):
        FocusedPlate(tmp_path, ["../other"], 11, 7)
    with pytest.raises(ValueError, match="No visible source mask"):
        FocusedPlate(tmp_path, ["missing"], 11, 7)
    with pytest.raises(ValueError, match="Mask does not match"):
        FocusedPlate(tmp_path, ["bad"], 11, 7)
    with pytest.raises(ValueError, match="No observed background"):
        FocusedPlate(tmp_path, ["full"], 11, 7)
    _write(tmp_path, 2, rgb)
    with pytest.raises(ValueError, match="consecutive PNG frames"):
        FocusedPlate(tmp_path, [], 11, 7)


def test_mixed_pixels_are_only_erased_and_fixed_trim_survives(tmp_path):
    rows = []
    for i in range(2):
        rgb = np.full((144, 180, 3), 180, np.uint8)
        flap = np.zeros(rgb.shape[:2], np.uint8)
        flap[46:70, 45:65] = 255
        rgb[:, 44] = (255, 210, 0)
        rgb[flap > 0] = 0
        mover = np.zeros_like(flap)
        if i == 0:
            extra = np.zeros_like(flap)
            extra[52:58, 66:76] = 255
            rgb[extra > 0] = (255, 0, 0)
            path = tmp_path / "erase" / "body"
            path.mkdir(parents=True)
            Image.fromarray(extra).save(path / "00000.png")
        else:
            mover[52:58, 120:130] = 255
            rgb[mover > 0] = (255, 0, 0)
        _write(tmp_path, i, rgb, flap=flap, body=mover)
        rows.extend([dict(id="body", frame_index=i, status="visible" if i else "occluded"),
                     dict(id="flap", frame_index=i, status="visible")])
    (tmp_path / "tracks.json").write_text(json.dumps({"tracks": rows}))
    plate = FocusedPlate(tmp_path, ["flap", "body"], 180, 144, anchored=["flap"])
    assert plate.original(0)[55, 70].tolist() == [255, 0, 0]
    assert plate.frame(0)[55, 70].tolist() == [180, 180, 180]
    assert plate.frame(0)[55, 44].tolist() == [255, 210, 0]
