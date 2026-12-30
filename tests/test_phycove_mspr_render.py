import json
from contextlib import contextmanager

import imageio_ffmpeg
import numpy as np
import pytest
from PIL import Image

from code2image.mspr.render import render


@pytest.fixture
def scene(tmp_path):
    source = tmp_path / "src"
    (source / "frames").mkdir(parents=True)
    (source / "masks" / "item").mkdir(parents=True)
    for i in range(3):
        image = np.full((48, 64, 3), 35 + 10*i, np.uint8)
        image[6:16, 5:15] = [0, 255, 0]
        if i == 0:
            mask = np.zeros(image.shape[:2], np.uint8)
            mask[29:41, 6:16] = 255
            image[mask > 0] = [255, 0, 0]
            Image.fromarray(mask).save(source / "masks/item/00000.png")
        Image.fromarray(image).save(source / "frames" / f"{i:05d}.png")
    return dict(width=64, height=48, fps=24, frames=3, view=np.eye(4).tolist(),
                K=[[40, 0, 32], [0, 40, 24], [0, 0, 1]])


def _asset(z, color):
    return dict(means=np.array([[0., 0., z]]), colors=np.array([color]),
                covariances=np.array([np.eye(3) * (.125*z)**2]), opacities=np.ones(1))


def _decode(path):
    video = imageio_ffmpeg.read_frames(str(path))
    info = next(video)
    assert info["size"] == (64, 48)
    assert info["fps"] == 24
    return np.stack([np.frombuffer(frame, np.uint8).reshape(48, 64, 3) for frame in video])


def test_render_depth_order_removal_and_empty_frames(tmp_path, scene):
    near, far = _asset(1, [0, 0, 1]), _asset(2, [1, 0, 0])
    far["opacities"] = np.ones((1, 1))
    frames = iter([[], [near, far], [far, near]])
    out = tmp_path / "render"
    report = render(tmp_path / "src", out, scene, ["item"], frames)
    json.dumps(report, allow_nan=False)
    assert report["frames_with_assets"] == report["peak_splats"] == 2
    assert report["plate"]["temporal_pixels"] > 0
    rgb = _decode(out / "draft.mp4")
    assert len(rgb) == 3
    assert rgb[0, 35, 10].max() < 60  # old foreground erased
    assert rgb[:, 10, 10, 1].min() > 220  # untouched object
    assert rgb[0, 24, 32].max() < 60  # no active assets
    assert rgb[1:, 24, 32, 2].min() > 210  # nearer splat wins regardless of list order


def test_render_keeps_prototype_and_guards_frame_count(tmp_path, scene):
    out, src = tmp_path / "render", tmp_path / "src"
    render(src, out, scene, [], [[], [_asset(1, [1, 0, 0])], []])
    path = out / "draft.mp4"
    assert _decode(path)[0, 35, 10, 0] > 220
    previous = path.read_bytes()
    for count in (2, 4):
        with pytest.raises(ValueError):
            render(src, out, scene, [], [[] for _ in range(count)])
        assert path.read_bytes() == previous
    with pytest.raises(ValueError, match="frame counts"):
        render(src, out, dict(scene, frames=1), [], [[]])


@pytest.mark.parametrize("chunk", [257, 65536])
def test_batched_splats_match_reference(chunk):
    from code2image.mspr.render import _rasterize
    from code2image.splat import render_splats

    rng = np.random.default_rng(21)
    bg = rng.integers(0, 256, (32, 48, 3), dtype=np.uint8)
    view = np.eye(4)
    K = np.array([[40, 0, 24], [0, 40, 16], [0, 0, 1]])
    n = 500
    means = rng.normal(size=(n, 3)) * [.3, .2, .2] + [0, 0, 1.]
    means[:2] = [[0, 0, -1], [100, 0, 1]]  # behind the camera and offscreen
    means[2:150] = [0, 0, 1]  # same-depth overlaps test stable ordering
    mat = rng.normal(0., .015, (n, 3, 3))
    cov = mat @ mat.transpose(0, 2, 1)
    cov[150] = np.eye(3)  # larger than a single small block
    colors = rng.random((n, 3))
    opacity = rng.random(n)
    opacity[2:150] = 1.
    opacity[200:350] = 0.
    inputs = (means, cov, colors, opacity, view, K, bg)
    expected = render_splats(*inputs)
    actual = _rasterize(*inputs, chunk=chunk)
    np.testing.assert_allclose(actual, expected, atol=1, rtol=0)
    np.testing.assert_array_equal(_rasterize(*inputs[:3], np.zeros(n), *inputs[4:]), bg)


def test_visible_source_payload_before_attachment(tmp_path, scene):
    out = tmp_path / "render"
    path = tmp_path / "src/masks/item/00000.png"
    prior = path.read_bytes()
    render(tmp_path / "src", out, scene, ["item"], [[], [], []], starts={"item": 1})
    assert path.read_bytes() == prior
    rgb = _decode(out / "draft.mp4")
    assert rgb[0, 35, 10, 0] > 220
    assert rgb[1, 35, 10].max() < 60


def test_staggered_deletions_preserve_prefix_and_exclude_old_pixels(tmp_path, scene, monkeypatch):
    src, out = tmp_path / "src", tmp_path / "render"
    (src / "masks/other").mkdir()
    originals, written = [], []
    for i in range(3):
        rgb = np.full((48, 64, 3), 70 + i, np.uint8)
        for name, x, color in [("item", 10, [255, 0, 0]), ("other", 50, [0, 255, 0])]:
            mask = np.zeros(rgb.shape[:2], np.uint8)
            mask[18:30, x-5:x+5] = 255
            rgb[mask > 0] = color
            rgb[30, x-5:x+5] = 20  # outside the mask, inside the expanded edge
            Image.fromarray(mask).save(src / "masks" / name / f"{i:05d}.png")
        originals.append(rgb)
        Image.fromarray(rgb).save(src / "frames" / f"{i:05d}.png")

    @contextmanager
    def capture(path, *args):
        path.touch()
        yield written.append

    monkeypatch.setattr("code2image.mspr.render.video_writer", capture)
    cuts = {"item": 1, "other": 2}
    report = render(src, out, scene, list(cuts), [[], [], []], removals=cuts)
    assert report["removed_from_frame"] == cuts
    assert report["frames_with_assets"] == 0
    np.testing.assert_array_equal(written[0], originals[0])
    np.testing.assert_array_equal(written[1][:, 32:], originals[1][:, 32:])
    assert written[1][24, 10].max() < 100
    assert written[2][24, 50].max() < 100
    assert report["plate"]["inpaint_pixels"] > 0


def test_removal_with_delayed_redraw_and_failed_rerun(tmp_path, scene):
    src, out = tmp_path / "src", tmp_path / "render"
    (src / "masks/other").mkdir()
    mask = np.zeros((48, 64), np.uint8)
    mask[6:16, 5:15] = 255
    for i in range(3):
        Image.fromarray(mask).save(src / "masks/other" / f"{i:05d}.png")
    asset = _asset(1, [0, 0, 1])
    render(src, out, scene, ["item", "other"], [[], [asset], [asset]],
           starts={"item": 1}, removals={"other": 2})
    path = out / "draft.mp4"
    rgb = _decode(path)
    assert rgb[0, 35, 10, 0] > 220
    assert rgb[1, 24, 32, 2] > 210
    assert rgb[1, 10, 10, 1] > 220 and rgb[2, 10, 10, 1] < 100
    previous = path.read_bytes()
    for bad in [{"other": -1}, {"other": 3}, {"other": True}, {"missing": 0}]:
        with pytest.raises(ValueError, match="Removals"):
            render(src, out, scene, ["other"], [[], [], []], removals=bad)
    with pytest.raises(ValueError):
        render(src, out, scene, ["other"], [[], []], removals={"other": 0})
    assert path.read_bytes() == previous
