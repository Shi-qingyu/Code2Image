import json
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pytest

from code2image.appearance import Cloud
from code2image.sam3d_backend import reconstruct


# A stand-in for Meta's notebook module. Exercise the actual process boundary
# and tensor shapes on CPU without installing torch in the renderer environment.
INFERENCE = """
import os
from pathlib import Path
import sys
import numpy as np

assert os.environ["CUDA_VISIBLE_DEVICES"] == "3"
assert os.environ["CONDA_PREFIX"] == sys.prefix

class Tensor:
    def __init__(self, data):
        self.data = np.asarray(data, dtype=np.float32)
    def detach(self): return self
    def float(self): return self
    def cpu(self): return self
    def numpy(self): return self.data

class Gaussian:
    get_xyz = Tensor([[1, 2, 3], [-1, 0, 0]])
    get_rotation = Tensor([[1, 1, 0, 0], [1, 0, 0, 0]])
    get_scaling = Tensor([[1, 2, 3], [2, 1, 1]])
    get_features = Tensor([[[np.sqrt(np.pi), 0, -10]], [[0, 0, 0]]])
    get_opacity = Tensor([[1], [0.25]])

class Inference:
    def __init__(self, config_file, compile):
        assert Path(config_file).read_text() == 'pipeline'
        assert not compile
        self.calls = 0

    def __call__(self, image, mask, seed):
        assert image.shape == (4, 6, 3) and image.dtype == np.uint8
        assert mask.dtype == bool and mask.shape == (4, 6)
        assert mask.sum() == 1 and mask[0, self.calls]
        self.calls += 1
        if self.calls == 2 and seed == 100:
            raise RuntimeError("failed on second instance")
        assert seed in (99, 100)
        return dict(gs=Gaussian(), rotation=Tensor([[1, 0, 0, 1]]),
                    translation=Tensor([[4, 5, 6]]), scale=Tensor([[2, 2, 2]]))
"""


@pytest.fixture
def repo(tmp_path):
    path = tmp_path / "sam 3d"
    (path / "notebook").mkdir(parents=True)
    (path / "notebook/inference.py").write_text(INFERENCE)
    (path / "checkpoints/hf").mkdir(parents=True)
    (path / "checkpoints/hf/pipeline.yaml").write_text("pipeline")
    Image.new("RGBA", (6, 4), "red").save(tmp_path / "image.png")
    return path


@pytest.fixture
def masks(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    masks = {}
    for i, name in enumerate(["../ball", "盒子"]):
        path = Path(f"{i}.png")
        mask = Image.new("L", (6, 4))
        mask.putpixel((i, 0), 1 if i == 0 else 255)
        mask.save(path)
        masks[name] = path
    return masks


def test_worker_and_camera_coordinates(tmp_path, repo, masks, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1,3")
    out = tmp_path / "raw"
    paths = reconstruct(Path("image.png"), masks, out, repo=repo, seed=99,
                        python=os.path.relpath(sys.executable), device="3")
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "1,3"
    assert paths.keys() == masks.keys()
    assert len(set(paths.values())) == 2
    meta = json.loads((out / "reconstruction.json").read_text())
    for name, path in paths.items():
        assert path.parent == out
        obj = meta["objects"][name]
        assert obj["asset"] == path.name
        assert obj["pose"] == dict(rotation=[1, 0, 0, 1], translation=[4, 5, 6], scale=[2]*3)
        cloud = Cloud.load(path)
        # Pose q_z(90°) acts on row vectors, followed by the camera XY flip.
        np.testing.assert_allclose(cloud.means, [[-2, 1, 3], [0, -1, 0]], atol=1e-7)
        np.testing.assert_allclose(cloud.covariances, [np.diag([9, 1, 4]), np.diag([1, 4, 1])],
                                   atol=1e-7)
        np.testing.assert_allclose(cloud.opacities, [1, 0.25])
        np.testing.assert_allclose(cloud.colors, [[1, 0.5, 0], [0.5, 0.5, 0.5]])


@pytest.mark.parametrize(("size", "message"), [((4, 6), "mask size"), ((6, 4), "empty")])
def test_reject_invalid_mask_before_inference(tmp_path, repo, size, message):
    mask = tmp_path / "mask.png"
    Image.new("L", size).save(mask)
    with pytest.raises(ValueError, match=message):
        reconstruct(tmp_path / "image.png", {"ball": mask}, tmp_path / "out", repo=repo)
    assert not (tmp_path / "out").exists()


def test_failed_worker_preserves_previous_export(tmp_path, repo, masks):
    out = tmp_path / "raw"
    out.mkdir()
    first = out / "object_000.npz"
    first.write_bytes(b"previous")
    with pytest.raises(RuntimeError, match="SAM 3D Objects inference failed"):
        reconstruct(tmp_path / "image.png", masks, out, repo=repo, device="3", seed=100)
    assert list(out.iterdir()) == [first]
    assert first.read_bytes() == b"previous"
