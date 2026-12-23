from fractions import Fraction
import json
import subprocess

import imageio_ffmpeg
from PIL import Image, ImageDraw
import pytest

from code2image.bench.phycove_media import check_clip
from code2image.video_edit.evidence import montage, overlay, prepare


def _clip(path, *, frames=96, fps=24, size="160x90", timestamps="setpts=PTS+1/TB"):
    # New object on the border for one frame between uniform samples.
    command = (f"color=black:s={size}:r={fps},"
               "drawbox=c=red:x=0:y=30:w=12:h=12:t=fill:enable='eq(n,48)'," + timestamps)
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-f", "lavfi",
                    "-copyts", "-i", command, "-enc_time_base:v", "filter", "-fps_mode", "passthrough",
                    "-frames:v", str(frames), "-c:v", "libx264", "-threads", "1", path], check=True)
    return path


def test_original_pts_uniform_sampling_and_late_entry(tmp_path):
    source = _clip(tmp_path / "secret_scene_name.mp4")
    out = tmp_path / "stage"
    info = prepare(source, out)
    assert json.loads((out / "frames.json").read_text()) == info
    assert "secret_scene_name" not in json.dumps(info)
    assert (info["width"], info["height"], info["fps"]) == (160, 90, 24)
    assert len(info["frames"]) == len(list((out / "frames").glob("*.png"))) == 96
    indices = info["indices"]
    assert sorted(set(indices)) == indices
    assert 12 <= len(indices) <= 16
    assert indices[0] == 0 and indices[-1] == 95 and 48 in indices
    for i, record in enumerate(info["frames"]):
        assert record["frame_index"] == i
        assert record["frame_number"] == i + 1
        assert record["time"] == i / 24
        assert record["pts"] * Fraction(info["time_base"]) == 1 + Fraction(i, 24)
    for i in (47, 48, 49):
        with Image.open(out / "frames" / f"{i:05d}.png") as image:
            assert image.mode == "RGB" and image.size == (160, 90)
            assert (image.getpixel((4, 34))[0] > 220) == (i == 48)


@pytest.mark.parametrize("settings,reason", [
    (dict(frames=97), "96 frames"),
    (dict(frames=95), "96 frames"),
    (dict(fps=25), "24 fps"),
    (dict(size="90x90"), "16:9"),
    # A sub-frame step that a 24 Hz output timestamp would conceal.
    (dict(timestamps=r"settb=1/12288,setpts=PTS+if(eq(N\,47)\,12\,0)"), "24 fps"),
])
def test_bad_timing_or_geometry_is_never_repaired(tmp_path, settings, reason):
    with pytest.raises(ValueError, match=reason):
        prepare(_clip(tmp_path / "bad.mp4", **settings), tmp_path)
    assert not (tmp_path / "frames.json").exists()


def test_overlay_and_planner_montage_use_observed_masks_only(tmp_path):
    frame = tmp_path / "blank.png"
    Image.new("RGB", (160, 90)).save(frame)
    frames = [frame] * 96
    folder = tmp_path / "masks" / "ball"
    folder.mkdir(parents=True)
    rows = []
    for i in range(96):
        x = 16 + i
        row = dict(frame_index=i, id="ball", status="occluded", mask_path=None,
                   center_px=None, bbox_px=None)
        if i != 48:
            mask = Image.new("L", (160, 90))
            ImageDraw.Draw(mask).rectangle((x, 50, x + 11, 61), fill=255)
            mask.save(folder / f"{i:05d}.png")
            row.update(status="visible", mask_path=f"masks/ball/{i:05d}.png",
                       center_px=[x + 6, 56], bbox_px=[x, 50, x + 12, 62])
        rows.append(row)
    tracks = {"tracks": rows}
    montage(frames, tracks, tmp_path, [47, 48], tmp_path / "sheet.png")
    with Image.open(tmp_path / "sheet.png") as image:
        assert image.crop((0, 0, 180, 20)).convert("L").getextrema()[1] > 180  # header
        assert image.getpixel((202, 180))[2] > 200  # left edge of the visible mask
        assert image.getpixel((220, 180)) == (0, 0, 0)  # object appearance retained
        assert not image.crop((512, 30, 1024, 288)).getbbox()

    output = tmp_path / "tracks.mp4"
    overlay(frames, tracks, tmp_path, output)
    assert check_clip(output)["size"] == [160, 90]
    reader = imageio_ffmpeg.read_frames(str(output))
    next(reader)
    for i, data in enumerate(reader):
        if i in (47, 48, 49):
            image = Image.frombytes("RGB", (160, 90), data)
            # Short trail on frame 48. No invented motion across missing frame 49.
            peak = image.crop((50, 53, 54, 58)).convert("L").getextrema()[1]
            assert (peak > 80) == (i == 47)
    assert not Image.open(frame).getbbox()


def test_montage_rejects_invalid_indices_and_external_masks(tmp_path):
    frame = tmp_path / "source.png"
    Image.new("RGB", (160, 90)).save(frame)
    row = dict(frame_index=0, id="id", status="visible", mask_path="../secret.png")
    output = tmp_path / "sheet.png"
    with pytest.raises(ValueError, match="timeline"):
        montage([frame], {"tracks": [row]}, tmp_path, [-1], output)
    with pytest.raises(ValueError, match="outside"):
        montage([frame], {"tracks": [row]}, tmp_path, [0], output)
    assert not output.exists()
