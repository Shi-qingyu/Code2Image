import json
from itertools import product

import numpy as np
import pytest
from PIL import Image

from code2image.mspr.geometry import Geometry, oriented_bounds


@pytest.fixture
def geometry(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    xyz = np.array(list(product(np.linspace(-1., 1., 12), [-.2, .2], [-.05, .05])))
    # Invisible outlier should not skew dimensions or generate particles.
    np.savez(source / "bar.npz", means=np.vstack([xyz, [1e4] * 3]),
             opacities=np.r_[np.ones(len(xyz)), .1],
             colors=np.tile([1., .5, 0.], (len(xyz) + 1, 1)))
    scene = dict(view=np.diag([-1, -1, 1, 1]).tolist(), objects=[
        dict(id="bar", asset="bar.npz", asset_scale=[2., 1., 1.]),
        dict(id="support", asset=None),
        dict(id="outside", asset=str(tmp_path / "external.npz")),
    ])
    (source / "scene_assets.json").write_text(json.dumps(scene))
    return Geometry(source, tmp_path / "outputs")


def test_geometry_axes_and_interpolated_centerline(geometry):
    info = geometry.call("inspect_asset", "bar")
    assert info["samples"] == 48
    assert info["mean_rgb"] == [255, 128, 0]
    box = geometry.call("estimate_dimensions", "bar")
    np.testing.assert_allclose(box["size_m"], [4., .4, .1])
    np.testing.assert_allclose(box["axes"], np.diag([-1., -1., 1.]), atol=1e-12)
    line = geometry.call("extract_centerline", "bar", count=16)
    assert line["interpolated"] == 4
    assert line["length_m"] == pytest.approx(4.)
    np.testing.assert_allclose(np.array(line["points_m"])[:, 0], np.linspace(2., -2., 16))
    json.dumps([info, box, line], allow_nan=False)


def test_rotated_bounds():
    xyz = np.array(list(product([-2., 2.], [-1., 1.], [-.5, .5])))
    root = np.sqrt(.5)
    axes = np.array([[root, root, 0.], [-root, root, 0.], [0., 0., 1.]])
    center, size, basis = oriented_bounds(xyz @ axes + [1., 2., 3.])
    np.testing.assert_allclose(center, [1., 2., 3.])
    np.testing.assert_allclose(size, [4., 2., 1.])
    np.testing.assert_allclose(basis, axes, atol=1e-12)


def test_geometry_previews_and_proxies(geometry):
    result = geometry.call("render_multiview", "bar")
    path = geometry.out / result["image"]
    assert path.parent == geometry.out
    with Image.open(path) as image:
        assert image.mode == "RGB" and (255, 128, 0) in set(image.getdata())
    for primitive in ("sphere", "capsule", "cylinder", "box", "ellipsoid"):
        fit = geometry.call("fit_primitive", "bar", primitive=primitive)
        assert np.linalg.det(fit["axes"]) == pytest.approx(1.)
        assert min(fit["size_m"]) > 0
        json.dumps(fit, allow_nan=False)
    shell = geometry.call("generate_shell", "bar", thickness_m=.01)
    np.testing.assert_allclose(shell["inner_size_m"], [3.98, .38, .09])
    samples = geometry.call("sample_particles", "bar", count=12)
    assert len(samples["points_m"]) == 12
    assert samples == geometry.call("sample_particles", "bar", count=12)
    json.dumps([shell, samples], allow_nan=False)


def test_geometry_hulls(geometry):
    pytest.importorskip("scipy")
    hull = geometry.call("compute_convex_hull", "bar")
    assert hull["volume_m3"] == pytest.approx(4 * .4 * .1)
    pieces = geometry.call("convex_decomposition", "bar", parts=2)
    assert len(pieces["parts"]) == 2
    assert 0 < pieces["volume_m3"] <= hull["volume_m3"]
    json.dumps([hull, pieces], allow_nan=False)


@pytest.mark.parametrize(("tool", "obj", "args"), [
    ("inspect_asset", "missing", {}),
    ("inspect_asset", "support", {}),
    ("inspect_asset", "outside", {}),
    ("inspect_asset", "bar", {"path": "/tmp/other.npz"}),
    ("render_multiview", "bar", {"out": "../preview.png"}),
    ("extract_centerline", "bar", {"count": 33}),
    ("fit_primitive", "bar", {"primitive": "mesh"}),
    ("sample_particles", "bar", {"count": True}),
    ("sample_particles", "bar", {"count": 1_000_000}),
    ("generate_shell", "bar", {"thickness_m": float("nan")}),
    ("convex_decomposition", "bar", {"parts": 9}),
    ("__class__", "bar", {}),
])
def test_geometry_rejects_out_of_scope_calls(geometry, tool, obj, args):
    with pytest.raises(ValueError):
        geometry.call(tool, obj, **args)
    assert not geometry.out.exists()
