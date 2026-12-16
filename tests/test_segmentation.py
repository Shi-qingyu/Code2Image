import json
import os
from pathlib import Path
import subprocess
import sys

from PIL import Image
import pytest

from code2image import segmentation


def test_sam3_interpreter_on_shared_workspace(tmp_path, monkeypatch):
    monkeypatch.setattr(segmentation, "__file__", str(tmp_path / "code2image/segmentation.py"))
    cpu = tmp_path / ".venv-sam3/bin/python"
    gpu = tmp_path / ".venv-sam3-gpu/bin/python"
    assert segmentation.default_python("0") == sys.executable
    for path in (cpu, gpu):
        path.parent.mkdir(parents=True)
        path.touch(mode=0o755)
    exists = Path.exists
    for driver in (True, False):
        def has_device(path):
            return driver if path == Path("/dev/nvidiactl") else exists(path)

        monkeypatch.setattr(Path, "exists", has_device)
        assert segmentation.default_python("0") == str(gpu if driver else cpu)
        assert segmentation.default_python(None) == str(cpu)
        assert segmentation.default_python("-1") == str(cpu)
    cpu.chmod(0o644)
    assert segmentation.default_python(None) == str(gpu)


@pytest.fixture
def image(tmp_path):
    path = tmp_path / "source.png"
    Image.new("RGB", (80, 40)).save(path)
    return path


def test_supplied_masks_require_no_model(image, tmp_path):
    alpha = tmp_path / "rgba.png"
    cutout = Image.new("RGBA", (80, 40), (255, 255, 255, 0))
    cutout.paste((0, 0, 0, 255), (4, 3, 15, 16))
    cutout.save(alpha)
    binary = tmp_path / "mask.png"
    mask = Image.new("L", (80, 40))
    mask.paste(1, (20, 21, 40, 29))
    mask.save(binary)

    out = tmp_path / "masks"
    files = segmentation.prepare_masks(
        image, {"小球": None, "../box": None}, out, python="no-such-python",
        masks={"小球": alpha, "../box": binary})
    assert all(p.parent == out for p in files.values())
    for name, box in [("小球", (4, 3, 15, 16)), ("../box", (20, 21, 40, 29))]:
        with Image.open(files[name]) as result:
            assert result.mode == "L" and result.getbbox() == box
            assert result.getextrema() == (0, 255)


def test_boxes_submitted_together_without_manual_overrides(image, tmp_path, monkeypatch):
    libraries = "/opt/python/torch/lib:/usr/local/cuda/compat:/other/torch/lib/:/usr/local/nvidia/lib64"
    monkeypatch.setenv("LD_LIBRARY_PATH", libraries)
    manual = tmp_path / "manual.png"
    Image.new("L", (80, 40), 255).save(manual)

    def worker(args, *, env, input, text, check):
        assert args[0] == "other-python" and check and text
        assert env["CUDA_VISIBLE_DEVICES"] == "5"
        assert env["LD_LIBRARY_PATH"] == "/usr/local/cuda/compat:/usr/local/nvidia/lib64"
        job = json.loads(input)
        assert job["image"] == str(image) and job["model"] == "model-dir"
        assert job["device"] == "cuda"
        assert [box for box, _ in job["items"]] == [[0, 0, 40, 20], [20, 10, 80, 40]]
        for box, path in job["items"]:
            mask = Image.new("L", (80, 40))
            mask.paste(255, tuple(map(int, box)))
            mask.save(path)

    monkeypatch.setattr(subprocess, "run", worker)
    boxes = {"a": [0, 0, 500, 500], "b": [0, 0, 1, 1], "c": [250, 250, 1000, 1000]}
    result = segmentation.prepare_masks(
        image, boxes, tmp_path / "masks", masks={"b": manual},
        python="other-python", model=Path("model-dir"), device="cuda", cuda_visible_devices="5")
    assert os.environ["LD_LIBRARY_PATH"] == libraries
    assert list(result) == ["a", "b", "c"]
    for name, box in [("a", (0, 0, 40, 20)), ("b", (0, 0, 80, 40)), ("c", (20, 10, 80, 40))]:
        with Image.open(result[name]) as mask:
            assert mask.getbbox() == box


@pytest.mark.parametrize("box", [None, [], [0, 1, 2, 1], [1, 0, 0, 100],
                                  [0, True, 10, 10], [0, 0, 1001, 9], [0, 0, 1, float("nan")]])
def test_bad_box_fails_before_model_load(image, tmp_path, box):
    with pytest.raises(ValueError, match="ball"):
        segmentation.prepare_masks(image, {"ball": box}, tmp_path, python="no-such-python")


def test_invalid_masks(image, tmp_path):
    manual = tmp_path / "manual.png"
    boxes = {"ball": None}
    with pytest.raises(ValueError, match="unknown mask"):
        segmentation.prepare_masks(image, boxes, tmp_path, masks={"typo": manual})
    for size, error in [((40, 80), "mask size"), ((80, 40), "empty foreground")]:
        Image.new("L", size).save(manual)
        with pytest.raises(ValueError, match=error):
            segmentation.prepare_masks(image, boxes, tmp_path, masks={"ball": manual})


def test_mask_output_cannot_replace_source(image, tmp_path):
    path = image.rename(tmp_path / "mask_000.png")
    with pytest.raises(ValueError, match="replacing an input"):
        segmentation.prepare_masks(path, {"ball": [1, 1, 200, 200]}, tmp_path)
    with Image.open(path) as source:
        assert source.mode == "RGB"


def test_failed_worker_does_not_reuse_existing_masks(image, tmp_path, monkeypatch):
    out = tmp_path / "masks"
    out.mkdir()
    old = out / "mask_000.png"
    Image.new("L", (80, 40), 255).save(old)
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: None)
    with pytest.raises(FileNotFoundError):
        segmentation.prepare_masks(image, {"ball": [1, 1, 200, 200]}, out)
    assert old.is_file()
