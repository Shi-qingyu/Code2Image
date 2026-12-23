import subprocess

import imageio_ffmpeg
from PIL import Image
import pytest

from code2image.bench.phycove_media import check_clip, compare


def _clip(path, *, frames=96, size="160x90", fps=24):
    # The switch from red to blue at frame 49 should survive the comparison.
    source = f"color=red:s={size}:r={fps},drawbox=c=blue:t=fill:enable='gte(n,48)'"
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-f", "lavfi",
                    "-i", source, "-frames:v", str(frames), "-c:v", "libx264",
                    "-threads", "1", path], check=True)
    return path


def test_check_clip_counts_decoded_frames(tmp_path):
    video = _clip(tmp_path / "source.mp4")
    assert check_clip(video) == dict(size=[160, 90], fps=24, frames=96, seconds=4)
    h3 = _clip(tmp_path / "edited.mp4", frames=107, size="168x96")
    assert check_clip(h3, generated=True) == dict(size=[168, 96], fps=24, frames=107, seconds=107 / 24)
    with pytest.raises(ValueError, match="96 frames"):
        check_clip(h3)
    video.write_bytes(b"bad video")
    with pytest.raises(ValueError, match="FFmpeg"):
        check_clip(video)


@pytest.mark.parametrize("settings,error", [
    (dict(frames=95), "96 frames"), (dict(fps=25), "24 fps"), (dict(size="90x90"), "16:9"),
])
def test_generated_clip_rejects_bad_media(tmp_path, settings, error):
    with pytest.raises(ValueError, match=error):
        check_clip(_clip(tmp_path / "bad.mp4", **settings), generated=True)


def test_comparison_preserves_timing_and_adds_header(tmp_path):
    source = _clip(tmp_path / "source.mp4")
    edited = _clip(tmp_path / "edited.mp4", frames=107, size="168x96")
    before = source.read_bytes(), edited.read_bytes()
    output = tmp_path / "review" / "comparison.mp4"
    compare([("Source", source), ("H3 + Draft", edited)], output)
    assert (source.read_bytes(), edited.read_bytes()) == before
    reader = imageio_ffmpeg.read_frames(str(output))
    meta = next(reader)
    assert meta["fps"] == 24 and "audio_codec" not in meta
    assert meta["size"] == (896, 290)
    count = 0
    for count, data in enumerate(reader, 1):
        if count in (48, 49):
            image = Image.frombytes("RGB", meta["size"], data)
            for x in (224, 672):
                assert image.getpixel((x, 164))[0 if count == 48 else 2] > 220
                assert image.crop((x - 150, 0, x + 150, 38)).convert("L").getextrema()[1] > 200
    assert count == 96


def test_comparison_refuses_short_or_overwritten_panels(tmp_path):
    source = _clip(tmp_path / "source.mp4")
    short = _clip(tmp_path / "short.mp4", frames=8)
    panels = [("Source", source), ("Draft", short)]
    with pytest.raises(ValueError, match="replace"):
        compare(panels, source)
    output = tmp_path / "comparison.mp4"
    with pytest.raises(ValueError, match="shorter"):
        compare(panels, output)
    assert not output.exists()
