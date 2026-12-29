"""Synthetic source-only M2/M3 and isolated oracle registration checks."""

import json

import numpy as np
from PIL import Image, ImageDraw
import pytest

from code2image.video_edit import assets, oracle, pose


def _save(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")


def test_ground_fit_with_outliers_and_shared_depth_scale():
    normal = np.array([0., -.8, -.6])
    rng = np.random.default_rng(1)
    x, z = rng.uniform([-1., 1.], [1., 5.], size=(600, 2)).T
    points = np.column_stack((x, (1. - .6*z)/.8, z))
    points[::4, 1] += .6
    n, h, coverage = assets._ground(points)
    np.testing.assert_allclose(normal, n, atol=1.e-6)
    assert h == pytest.approx(1.) and coverage == pytest.approx(.75)
    basis = assets._basis(n, np.eye(3))
    np.testing.assert_allclose(np.linalg.det(basis), 1.)
    np.testing.assert_allclose(basis[:, 2], normal, atol=1.e-6)
    assert assets._depth_scale(z, z*1.5) == pytest.approx(2/3)
    with pytest.raises(ValueError, match="shared pixels"):
        assets._depth_scale(z, np.zeros_like(z))


def _fixtures(root):
    # Static camera. No true poses, masks or edited RGB are supplied to M3
    # beyond the observed tracks and a single registered sphere.
    K = np.array([[200., 0., 79.5], [0., 200., 44.5], [0., 0., 1.]])
    view = np.eye(4)
    eye = np.array([0., -3., 1.2])
    view[:3, :3] = assets._basis(np.array([0., -3., -1.])/np.sqrt(10.), K)
    view[:3, 3] = -view[:3, :3] @ eye
    objects = [
        dict(id="floor", shape="plane", position=[0, 0, 0], size=[5., 5., .01], dynamic=False),
        dict(id="ball", shape="sphere", position=[0, 0, .16], size=[.32]*3,
             keyframe=3, resting_on="floor", dynamic=True),
    ]
    scene = dict(K=K.tolist(), source_K=K.tolist(), source_size=[160, 90], view=view.tolist(),
                 frames=7, fps=24, width=160, height=90, camera_position=eye.tolist(), objects=objects)
    (root / "frames").mkdir()
    (root / "masks/ball").mkdir(parents=True)
    rows = []
    for i in range(7):
        image = Image.new("RGB", (160, 90), "white")
        mask = Image.new("L", (160, 90))
        x, y = np.rint(pose._project(np.array([(i-3)*.11, 0., .16]), K, view)).astype(int)
        visible = i not in (0, 4)
        path = f"masks/ball/{i:05d}.png" if visible else None
        if visible:
            ImageDraw.Draw(mask).ellipse((x-10, y-10, x+10, y+10), fill=255)
            image.paste("red", (0, 0, 160, 90), mask)
            mask.save(root / path)
        image.save(root / "frames" / f"{i:05d}.png")
        rows.append(dict(frame_index=i, id="ball", mask_path=path,
                         status="visible" if visible else "occluded",
                         confidence=1.0 if i == 3 else .85, bbox_px=mask.getbbox()))
    _save(root / "scene_assets.json", scene)
    _save(root / "tracks.json", dict(tracks=rows))
    return scene, rows


def test_select_body_keyframe_and_exclude_missing(tmp_path):
    scene, rows = _fixtures(tmp_path)
    assert assets._keyframe(tmp_path, scene["objects"][1], rows, (160, 90)) == 3
    with pytest.raises(ValueError, match="no visible mask"):
        assets._keyframe(tmp_path, scene["objects"][1], rows[:1], (160, 90))


def test_visual_replay_from_source_without_oracle(tmp_path):
    pytest.importorskip("cv2")
    pytest.importorskip("scipy")
    scene, rows = _fixtures(tmp_path)
    assets._plate(tmp_path, {"ball": dict(enumerate(rows))}, (160, 90), range(7), (160, 90), tmp_path)
    assert np.array(Image.open(tmp_path / "background.png")).min() == 255
    pose.estimate(dict(source=tmp_path, out=tmp_path))
    with np.load(tmp_path / "poses.npz", allow_pickle=False) as states:
        assert states["ids"].tolist() == ["floor", "ball"]
        assert states["positions"].shape == (7, 2, 3)
        assert states["observed"][:, 1].tolist() == [False, True, True, True, False, True, True]
        assert states["confidence"][4, 1] == 0
        np.testing.assert_allclose(states["positions"][:, 1, 2], .16, atol=.005)
        np.testing.assert_allclose(states["positions"][:, 1, 0], (np.arange(7)-3)*.11, atol=.035)
        np.testing.assert_allclose(states["rotations"][3, 1], np.eye(3))
        np.testing.assert_allclose(np.linalg.det(states["rotations"]), 1., atol=1.e-6)
    scene = json.loads((tmp_path / "scene.json").read_text())
    with np.load(tmp_path / "visual_replay/motion/00000.npz", allow_pickle=False) as state:
        assert state["ball__present"]
        np.testing.assert_allclose(scene["objects"][1]["position"], state["ball__pos"])
        np.testing.assert_allclose(scene["objects"][1]["rotation"], state["ball__rot"])


def test_oracle_relative_rotation_rescaling_and_absence(tmp_path):
    path = tmp_path / "ball.npz"
    np.savez(path, means=np.ones((2, 3)), covariances=np.eye(3)[None],
             colors=np.ones((2, 3)), opacities=np.ones(2))
    view = np.diag([1., -1., -1., 1.])
    camera = dict(projection="perspective", sensor_fit="AUTO", resolution=[320, 180],
                  lens_mm=30., sensor_width_mm=36., shift_x=.1, shift_y=-.1,
                  matrix_world=np.eye(4).tolist())
    obj = dict(id="ball", dynamic=True, size=[.2]*3, asset=str(path), keyframe=1)
    scene = dict(width=160, height=90, view=view.tolist(), objects=[obj], fps=24, frames=3)
    frames = []
    for i in range(3):
        transform = np.eye(4)
        transform[:3, :3] = np.linalg.matrix_power(np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]), i)
        transform[0, 3] = i
        frames.append(dict(frame_index=i+1, time_sec=i/24, camera_matrix_world=camera["matrix_world"],
                           B01=dict(matrix_world=transform.tolist(), present=True)))
    gt = dict(scene="a", case_id="source", frames=frames, objects={"B01": {"radius": .2}},
              camera=camera, fps=24, units="m")
    src, dst = tmp_path / "source.json", tmp_path / "edited.json"
    _save(src, gt)
    gt["case_id"] = "removed"
    frames[2]["B01"] = {"present": False}
    _save(dst, gt)
    out = tmp_path / "oracle"
    calibrated = oracle.write_motion(scene, src, dst, {"ball": "B01"}, out)
    assert scene["objects"][0]["asset"] == str(path)
    assert calibrated["K"][0][2] == pytest.approx(79.5 - 16)
    with np.load(calibrated["objects"][0]["asset"], allow_pickle=False) as values:
        np.testing.assert_allclose(values["means"], 2.)
        np.testing.assert_allclose(values["covariances"][0], np.eye(3)*4)
    with np.load(out / "motion/00001.npz", allow_pickle=False) as state:
        np.testing.assert_allclose(state["ball__rot"], np.eye(3))
        np.testing.assert_allclose(state["ball__pos"], [1., 0., 0.])
    with np.load(out / "motion/00002.npz", allow_pickle=False) as state:
        assert not state["ball__present"]
    with pytest.raises(ValueError, match="unique source GT ID"):
        oracle.write_motion(scene, src, dst, {}, out)


@pytest.mark.parametrize("with_fill", [False, True])
def test_asset_registration_with_mock_decoder(tmp_path, monkeypatch, with_fill):
    """Keep the real camera, joint registration, mesh and covariance exports."""
    from contextlib import nullcontext
    from types import SimpleNamespace

    pytest.importorskip("cv2")
    pytest.importorskip("scipy")
    trimesh = pytest.importorskip("trimesh")
    from code2image import genesis_reconstruction as recon

    scene, rows = _fixtures(tmp_path)
    inventory = [dict(id="ball", appearance="textured object", motion="moving right")]
    bodies = [dict(id="ball", dynamic=True, shape="mesh" if with_fill else "sphere",
                   material_candidates=["rubber"], size_m=[.32]*3, resting_on=None)]
    if with_fill:
        inventory.append(dict(id="water", appearance="clear liquid", motion="sloshes",
                              keyframe=3, bbox_2d=[470, 450, 530, 510]))
        bodies.append(dict(id="water", dynamic=True, shape="mesh", material_candidates=["water"],
                           simulation_material="liquid", resting_on=None,
                           fill=dict(container="ball", section="round", fraction=.7)))
        rows.extend(dict(frame_index=i, id="water", status="unknown", confidence=0.,
                         mask_path=None) for i in range(7))
        _save(tmp_path / "tracks.json", dict(tracks=rows))
    _save(tmp_path / "inventory.json", dict(objects=inventory))
    _save(tmp_path / "scene_plan.json", dict(objects=bodies, contact_chain=[]))
    _save(tmp_path / "frames.json", dict(width=160, height=90, fps=24, frames=list(range(7))))
    K, view = np.array(scene["K"]), np.array(scene["view"])
    yy, xx = np.indices((90, 160))
    rays = np.stack([xx, yy, np.ones_like(xx)], -1) @ np.linalg.inv(K).T
    depth = -1.2/np.minimum(-.01, rays @ view[:3, 2])
    points = rays * depth[..., None] * [-1., -1., 1.]
    intrinsics = np.diag([1/160, 1/90, 1.]) @ K
    tensor = SimpleNamespace(permute=lambda *args: SimpleNamespace(contiguous=lambda: points))
    prediction = dict(pointmap=tensor, intrinsics=intrinsics)

    class Model:
        _pipeline = SimpleNamespace(device=nullcontext(), compute_pointmap=lambda img: prediction)

        def merge_mask_to_rgba(self, image, mask):
            return image

        def __call__(self, image, mask, seed, pointmap):
            assert pointmap is points
            return {}

    def observe(obj, result, mask, depth, rotation, ratio, pad, path):
        mesh = trimesh.creation.icosphere(subdivisions=2, radius=.16)
        vertices = np.asarray(mesh.vertices)
        n = len(vertices)
        np.savez(path, vertices=vertices, faces=mesh.faces, rgba=np.ones((n, 4), np.uint8),
                 means=vertices, scales=np.full((n, 3), .01), quats=np.tile([1., 0., 0., 0.], (n, 1)),
                 dc=np.zeros((n, 3)), opacity=np.ones(n))
        bounds = np.array(Image.fromarray(mask).getbbox()).reshape(2, 2) - .5
        center = view[:3, :3] @ np.array([0., 0., .16]) + view[:3, 3]
        return recon.Observation(path, bounds, np.array([.32]*3), center, vertices @ rotation.T, None, {})

    monkeypatch.setattr(assets, "_array", np.asarray)
    monkeypatch.setattr(recon, "_observe", observe)
    assets.reconstruct(dict(source=tmp_path, out=tmp_path, width=160, seed=0), model=Model())
    result = json.loads((tmp_path / "scene_assets.json").read_text())
    assert result["ground_inliers"] > .95
    assert result["calibration"]["scale_source"] == "gpt_size_m"
    item, *contents, support = result["objects"]
    assert support["shape"] == "plane" and support["asset"] is None
    assert item["keyframe"] == 3
    with np.load(item["asset"], allow_pickle=False) as cloud:
        assert np.all(np.linalg.eigvalsh(cloud["covariances"]) > 0)
    np.testing.assert_allclose(item["size"], [.32, .32, .32], atol=.025)
    if with_fill:
        water, = contents
        assert item["hollow"] and water["reconstruction"]["proxy"] == "cavity"
        assert trimesh.load_mesh(water["mesh"]).is_volume
        with np.load(water["asset"]) as cloud:
            assert (abs(cloud["means"]) <= np.asarray(water["size"])/2).all()
            assert np.all(np.linalg.eigvalsh(cloud["covariances"]) > 0)
        pose.estimate(dict(source=tmp_path, out=tmp_path))
        with np.load(tmp_path / "poses.npz") as poses:
            assert not poses["observed"][:, 1].any()
            delta = np.array(water["position"]) - item["position"]
            np.testing.assert_allclose(poses["positions"][:, 1],
                poses["positions"][:, 0] + poses["rotations"][:, 0] @ delta)
