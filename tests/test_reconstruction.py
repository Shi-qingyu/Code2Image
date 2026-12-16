import io
from itertools import product
import json
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image
import pytest

from code2image.__main__ import main
from code2image.appearance import Cloud
from code2image.geometry import camera_matrices, rotation
from code2image.reconstruction import place_objects, register_cloud, split_plan
from code2image.scene import parse_scene


def sample():
    return {
        "camera": {"eye": [0, -3, 1], "target": [0, 0, 1]},
        "objects": [
            {"id": "ball", "position": [0, 0, 1.2], "bbox_2d": [400, 400, 600, 600],
             "material": "rubber", "gaussians": [{"shape": "sphere", "scale": [.1]*3}]},
            {"id": "floor", "position": [0, 0, .5], "static": True,
             "gaussians": [{"scale": [1, 1, .03]}]},
        ],
    }


def corners():
    means = np.array(list(product([-1, 1], repeat=3))) * [1, 2, 3] + [2, 3, 4]
    return Cloud(means, np.tile(np.diag([.01, .02, .03]), (8, 1, 1)),
                 np.ones((8, 3)), np.ones(8))


def test_oriented_registration_and_covariance():
    data = sample()
    data["objects"][0].update(rotation=[0, 0, 1, 1], gaussians=[
        {"shape": "box", "rotation": [1, 0, 0, 1], "position": [0, .2, 0],
         "scale": [.3, .2, .3]}])
    scene, _, _ = split_plan(data)
    obj = scene.objects[0]
    view, _ = camera_matrices(scene)
    raw = corners()
    part = obj.gaussians[0]
    axes = rotation(part.rotation)
    oriented = raw.transform([5, -2, 3], view[:3, :3] @ rotation(obj.rotation) @ axes)
    fitted, cloud, metadata = register_cloud(obj, oriented, view[:3, :3])
    np.testing.assert_allclose(fitted.gaussians[0].scale, [.1, .2, .3])
    assert metadata["meters_per_unit"] == pytest.approx(.1)
    np.testing.assert_allclose(cloud.means, (raw.means - [2, 3, 4]) @ axes.T * .1 + part.position)
    np.testing.assert_allclose(cloud.covariances, axes @ raw.covariances @ axes.T * .01,
                               atol=1e-13)
    np.testing.assert_array_equal(raw.colors, cloud.colors)


def test_explicit_support_and_collision_safety():
    data = sample()
    data["objects"][0].update(resting_on="floor", position=[0, 0, .51])
    scene, boxes, supports = split_plan(data)
    assert boxes == {"ball": [400, 400, 600, 600]}
    assert place_objects(scene, supports).objects[0].position[2] == pytest.approx(.63)
    with pytest.raises(ValueError, match="initial overlap"):
        place_objects(scene, {})
    with pytest.raises(ValueError, match="cycle"):
        place_objects(scene, dict(supports, floor="ball"))
    data["objects"][0]["position"][0] = 3
    with pytest.raises(ValueError, match="missing horizontal support"):
        place_objects(split_plan(data)[0], supports)


def test_bad_annotations_strict_without_changing_normal_contract():
    data = sample()
    with pytest.raises(ValueError, match="bbox_2d"):
        parse_scene(data)
    data["objects"][0]["bbox_2d"] = [0, 0, 1100, 100]
    with pytest.raises(ValueError, match="1000"):
        split_plan(data)
    data["objects"][0].pop("bbox_2d")
    data["objects"][0]["resting_on"] = "absent"
    with pytest.raises(ValueError, match="resting_on"):
        split_plan(data)


@pytest.mark.parametrize("cached", [True, False])
def test_image_to_draft_and_mixed_h3_inputs(tmp_path, monkeypatch, cached):
    src = tmp_path / "source.png"
    Image.new("RGB", (160, 90)).save(src)
    out = tmp_path / "run"
    folder = out / "prompt"
    raw = tmp_path / "raw.npz"
    cloud = corners()
    np.savez(raw, means=cloud.means, colors=cloud.colors,
             covariances=cloud.covariances, opacities=cloud.opacities)

    def chat(req, timeout):
        body = json.loads(req.data)
        assert "bbox_2d" in body["messages"][0]["content"]
        assert "data:image/png" in body["messages"][1]["content"][1]["image_url"]["url"]
        reply = {"choices": [{"message": {"content": json.dumps(sample())}}]}
        return io.BytesIO(json.dumps(reply).encode())

    def reconstruct(image, masks, dest, **kwargs):
        assert not cached and kwargs["seed"] == 17 and image == src
        assert kwargs["device"] == "3" and dest == folder / "raw"
        with Image.open(masks["ball"]) as mask:
            assert mask.getbbox() == (64, 36, 96, 54)
        return {"ball": raw}

    monkeypatch.setattr("code2image.planner.urlopen", chat)
    monkeypatch.setattr("code2image.sam3d_backend.reconstruct", reconstruct)
    args = ["baseline", "--sam3d", "--prompt", "落球", "--image", str(src),
            "--planner-url", "http://test/v1", "--devices", "" if cached else "3",
            "--out", str(out), "--seed", "17", "--samples", "32", "--draft-only"]
    if cached:
        args += ["--sam3d-cloud", f"ball={raw}"]
    else:
        (tmp_path / "notebook").mkdir()
        (tmp_path / "notebook/inference.py").touch()
        (tmp_path / "pipeline.yaml").touch()
        args += ["--sam3d-repo", str(tmp_path), "--sam3d-config", str(tmp_path / "pipeline.yaml")]
        mask = Image.new("L", (160, 90))
        mask.paste(255, (64, 36, 96, 54))
        mask.save(tmp_path / "ball.png")
        args += ["--mask", f"ball={tmp_path / 'ball.png'}"]
    main(args)
    assert json.loads((out / "planned.json").read_text())["objects"][0]["bbox_2d"]
    scene = parse_scene(json.loads((folder / "scene.json").read_text()))
    np.testing.assert_allclose(scene.objects[0].position, [0, 0, 1])
    assert scene.objects[0].gaussians[0].scale == (.1, .1, .1)
    record = json.loads((folder / "registration.json").read_text())["objects"]["ball"]
    assert record["raw"] == str(raw)
    assert len(Cloud.load(Path(record["asset"])).means) == 8
    with np.load(folder / "trajectory.npz") as tr:
        assert tr["positions"].shape == (124, 2, 3)
        assert tr["positions"][6, 0, 2] < 1
    assert json.loads((folder / "contacts.json").read_text())[0]["time"] == pytest.approx(.275, abs=.002)
    draft = folder / "hybrid.mp4"
    reader = imageio_ffmpeg.read_frames(str(draft))
    assert next(reader)["size"] == (512, 288) and sum(1 for _ in reader) == 124
    request = json.loads((folder / "final.request.json").read_text())
    assert [c["uri"] for c in request["conditions"]] == [src.as_uri(), draft.as_uri()]
    assert not (folder / "final.mp4").exists()


def test_partial_rerun_cannot_overwrite_cached_cloud(tmp_path, capsys):
    data = sample()
    data["prompt"] = "落球"
    data["objects"][1]["bbox_2d"] = [100, 800, 900, 950]
    scene = tmp_path / "input.json"
    scene.write_text(json.dumps(data))
    image = tmp_path / "source.png"
    Image.new("RGB", (160, 90)).save(image)
    cached = tmp_path / "input/raw/object_000.npz"
    cached.parent.mkdir(parents=True)
    cached.write_bytes(b"original")
    with pytest.raises(SystemExit):
        main(["baseline", "--sam3d", "--scene", str(scene), "--image", str(image),
              "--sam3d-cloud", f"ball={cached}", "--out", str(tmp_path), "--draft-only"])
    assert "protect the input cloud" in capsys.readouterr().err
    assert cached.read_bytes() == b"original"


def test_missing_sam3d_install_fails_before_planner(tmp_path, capsys):
    image = tmp_path / "source.png"
    Image.new("RGB", (160, 90)).save(image)
    with pytest.raises(SystemExit):
        main(["baseline", "--sam3d", "--prompt", "落球", "--image", str(image),
              "--planner-url", "http://test/v1", "--sam3d-repo", str(tmp_path),
              "--out", str(tmp_path), "--draft-only"])
    assert "Missing SAM 3D Objects checkout" in capsys.readouterr().err


def test_export_masks_without_checkpoint_or_h3(tmp_path):
    data = sample()
    scene = tmp_path / "shot.json"
    scene.write_text(json.dumps(data))
    image, mask = tmp_path / "frame.png", tmp_path / "foreground.png"
    Image.new("RGB", (48, 24)).save(image)
    Image.new("L", (48, 24), 255).save(mask)
    main(["baseline", "--sam3d", "--scene", str(scene), "--image", str(image),
          "--mask", f"ball={mask}", "--out", str(tmp_path), "--devices", "",
          "--sam3d-repo", str(tmp_path / "absent"), "--masks-only"])
    folder = tmp_path / "shot" / "masks"
    index = json.loads((folder / "index.json").read_text())
    assert index["objects"]["ball"]["bbox_2d"] == [400, 400, 600, 600]
    assert (folder / index["objects"]["ball"]["file"]).is_file()
    assert not (folder.parent / "final.request.json").exists()
