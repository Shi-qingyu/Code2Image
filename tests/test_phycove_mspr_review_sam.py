"""The review adapters can be exercised without loading Torch or model weights."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from code2image.mspr.review.sam import wrap_reconstructor, wrap_segment


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _pixels(path):
    with Image.open(path) as image:
        return np.array(image)


def test_segment_archives_repeated_prompts_and_every_candidate(tmp_path):
    calls = tmp_path / "02_sam3/calls"
    image = Image.new("RGB", (9, 6), (10, 20, 30))
    boxes = [[.25, 0., 2., 4.5], [4., 1., 8., 5.]]
    masks = np.zeros((2, 6, 9), bool)
    masks[0, :5, :2] = True
    invocations = []

    def segment(i, frame, prompts):
        assert frame is image and prompts is boxes
        path = calls / f"{len(invocations):04d}"
        assert _read(path / "status.json")["status"] == "started"
        invocations.append(i)
        return zip(masks, [np.float32(.625), 0.], strict=True)

    wrapped = wrap_segment(segment, tmp_path)
    for index in range(2):
        result = wrapped(7, image, boxes)
        assert iter(result) is result
        first, confidence = next(result)  # the second output remains unused
        assert np.shares_memory(first, masks) and confidence == .625
        folder = calls / f"{index:04d}"
        assert _read(folder / "status.json") == dict(operation="segment", status="ok")
        assert _read(folder / "input/request.json") == dict(frame_index=7, boxes_xyxy_px=boxes)
        np.testing.assert_array_equal(_pixels(folder / "input/image.png"), np.asarray(image))
        records = _read(folder / "output/candidates.json")["candidates"]
        assert [r["confidence"] for r in records] == [.625, 0.]
        assert [r["area_px"] for r in records] == [10, 0]
        for j, record in enumerate(records):
            assert record["prompt_index"] == j
            np.testing.assert_array_equal(_pixels(folder / "output" / record["mask"]), masks[j] * 255)
    assert invocations == [7, 7]
    data = [masks[1]]
    assert wrap_segment(lambda *args: data, tmp_path)(8, image, boxes[:1]) is data
    assert (calls / "0002/output/mask_0000.png").is_file()


def test_segment_iteration_failure_retains_partial_result_and_redacts_error(tmp_path):
    def segment(*args):
        yield np.ones((4, 8), bool), .9
        raise RuntimeError("sensitive message")

    with pytest.raises(RuntimeError, match="sensitive message"):
        wrap_segment(segment, tmp_path)(0, Image.new("RGB", (8, 4)), [[0, 0, 4, 4]] * 2)
    folder = tmp_path / "02_sam3/calls/0000"
    assert _read(folder / "status.json") == dict(
        operation="segment", status="error", error_type="RuntimeError")
    assert (folder / "output/mask_0000.png").is_file()
    assert all("sensitive" not in p.read_text() for p in folder.rglob("*.json"))


def test_reconstructor_logs_raw_inputs_pose_mesh_and_shared_pointmap(tmp_path):
    rgb = np.full((4, 8, 3), [32, 64, 96], np.uint8)
    mask = np.zeros((4, 8), bool)
    mask[:, 4:] = True
    rgba = np.dstack([rgb, mask.astype(np.uint8) * 255])
    xyz = np.arange(96, dtype=np.float32).reshape(4, 8, 3)
    depth_result = dict(pointmap=xyz.transpose(2, 0, 1), intrinsics=np.eye(3))
    mesh = SimpleNamespace(vertices=np.eye(3), faces=np.array([[2, 0, 1]], dtype=np.int32))
    colors = np.arange(12, dtype=np.uint8).reshape(3, 4)
    glb = SimpleNamespace(visual=SimpleNamespace(vertex_colors=colors))
    fields = dict(xyz=np.arange(33, dtype=np.float32).reshape(11, 3),
                  scaling=np.full((11, 3), .01, np.float32),
                  rotation=np.tile([1., 0., 0., 0.], (11, 1)),
                  features=np.arange(132, dtype=np.float16).reshape(11, 4, 3),
                  opacity=np.full((11, 1), .25, np.float32))
    gs = SimpleNamespace(**{"get_" + key: value for key, value in fields.items()})
    prediction = dict(rotation=np.array([1., 0., 0., 0.]), scale=np.ones(3), translation=np.arange(3),
                      mesh=[mesh], gs=gs, glb=glb,
                      private="do not persist", hidden_states=object())

    def depth(image):
        assert image is rgba
        return depth_result

    class Model:
        _pipeline = SimpleNamespace(compute_pointmap=depth, device="cpu")

        def merge_mask_to_rgba(self, image, fg):
            assert image is rgb and fg is mask
            return rgba

        def __call__(self, image, fg, seed, pointmap):
            assert image is rgb and fg is mask and seed == 9 and pointmap is xyz
            return prediction

    model = wrap_reconstructor(Model(), tmp_path)
    assert model._pipeline.device == "cpu"
    model.set_context(frame_index=12)
    assert model._pipeline.compute_pointmap(model.merge_mask_to_rgba(rgb, mask)) is depth_result
    model.set_context(frame_index=12, object_id="shape")
    assert model(rgb, mask, seed=9, pointmap=xyz) is prediction
    model.set_context(frame_index=20)
    assert model(rgb, mask, 9, xyz) is prediction
    calls = tmp_path / "03_sam3d/calls"
    a, b, c = (calls / f"{i:04d}" for i in range(3))
    assert _read(a / "status.json") == dict(operation="compute_pointmap", status="ok")
    assert _read(b / "status.json") == dict(operation="reconstruct", status="ok")
    assert _read(c / "input/request.json")["object_id"] is None
    request = _read(b / "input/request.json")
    assert (request["frame_index"], request["object_id"], request["seed"]) == (12, "shape", 9)
    for folder in (a, b, c):
        np.testing.assert_array_equal(_pixels(folder / "input/image.png"), rgb)
        np.testing.assert_array_equal(_pixels(folder / "input/mask.png"), mask * 255)
    for folder in (a / "output", b / "input", c / "input"):
        np.testing.assert_array_equal(np.load(folder / "pointmap.npy", allow_pickle=False), xyz)
        assert _pixels(folder / "depth.png").shape == mask.shape
    assert _read(a / "output/prediction.json")["intrinsics"] == np.eye(3).tolist()
    data = _read(b / "output/prediction.json")
    assert data["rotation"] == [1., 0., 0., 0.] and data["gaussians"] == 11
    assert data["asset_space"] == "sam3d_before_registration"
    assert data["raw_gaussians"]["features"] == [11, 4, 3]
    assert data["mesh"]["faces"] == 1 and data["mesh"]["vertices"] == 3
    with np.load(b / "output/mesh.npz", allow_pickle=False) as raw:
        np.testing.assert_array_equal(raw["vertices"], mesh.vertices)
        np.testing.assert_array_equal(raw["faces"], mesh.faces)
        np.testing.assert_array_equal(raw["vertex_colors"], colors)
    with np.load(b / "output/raw_gaussians.npz", allow_pickle=False) as raw:
        assert set(raw.files) == set(fields)
        for name, expected in fields.items():
            assert raw[name].dtype == expected.dtype
            np.testing.assert_array_equal(raw[name], expected)
    assert all("do not persist" not in p.read_text() for p in calls.rglob("*.json"))


def test_reconstructor_failure_keeps_inputs_without_exception_message(tmp_path):
    def fail(*args, **kwargs):
        raise ValueError("secret")

    fail._pipeline = SimpleNamespace(compute_pointmap=fail)
    model = wrap_reconstructor(fail, tmp_path)
    with pytest.raises(ValueError, match="secret"):
        model._pipeline.compute_pointmap(np.full((5, 7, 4), 255, np.uint8))
    with pytest.raises(ValueError, match="secret"):
        model(np.zeros((5, 7, 3), np.uint8), np.ones((5, 7), bool), seed=3)
    for i, operation in enumerate(["compute_pointmap", "reconstruct"]):
        folder = tmp_path / "03_sam3d/calls" / f"{i:04d}"
        assert _read(folder / "status.json") == dict(
            operation=operation, status="error", error_type="ValueError")
        assert (folder / "input/request.json").is_file() and (folder / "input/image.png").is_file()
