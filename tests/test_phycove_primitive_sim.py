"""Check collision geometry and MPM sampling without a Genesis installation."""

import runpy
import sys
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from code2image.video_edit.asset_edits import edit_geometry
from code2image.video_edit.primitives import body_parts, plan_geometry, rotation


@pytest.fixture
def worker(monkeypatch):
    def quat(R):
        # Z rotations used below, in Genesis wxyz order.
        a = np.arctan2(R[1, 0], R[0, 0]) / 2
        return np.cos(a), 0, 0, np.sin(a)

    gs = SimpleNamespace(morphs=SimpleNamespace(Sphere=dict, Cylinder=dict, Box=dict, MJCF=dict),
                         utils=SimpleNamespace(geom=SimpleNamespace(R_to_quat=quat)))
    monkeypatch.setitem(sys.modules, "genesis", gs)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace())
    monkeypatch.delitem(sys.modules, "code2image.genesis_sim", raising=False)
    return runpy.run_module("code2image.genesis_sim")


@pytest.fixture
def morph(worker):
    return worker["_morph"]


def _object(spec):
    plan = plan_geometry(spec, "compound")
    return dict(id="test", position=[1, 2, 3], rotation=rotation([0, 0, -90]),
                shape=plan["shape"], size=plan["size_m"], parts=body_parts(plan, [1, 0, 0]))


@pytest.mark.parametrize("shape,size,expected", [
    ("cylinder", [.4, .4, .6], dict(radius=.2, height=.6)),
    ("sphere", [.4, .4, .4], dict(radius=.2)),
    ("box", [.4, .6, .8], dict(size=(.4, .6, .8))),
])
def test_single_native_body(morph, shape, size, expected):
    result = morph(_object(dict(shape=shape, size_m=size)), True)
    assert result["fixed"] and result["pos"] == (1, 2, 3)
    for k, value in expected.items():
        assert result[k] == pytest.approx(value)


@pytest.mark.parametrize("shape,size,expected", [
    ("capsule", [.2, .2, .8], [.1, .3]),
    ("ellipsoid", [.2, .4, .8], [.1, .2, .4]),
])
def test_single_round_body(morph, tmp_path, shape, size, expected):
    obj = _object(dict(shape=shape, size_m=size))
    result = morph(obj, False, path=tmp_path / "asset.xml")
    body = ET.parse(result["file"]).find("worldbody/body")
    assert body.find("freejoint").get("name")
    geom, = body.findall("geom")
    assert geom.get("type") == shape
    np.testing.assert_allclose(np.fromstring(geom.get("size"), sep=" "), expected)


@pytest.mark.parametrize("fixed", [False, True])
def test_assembly_keeps_open_cavity_with_one_parent_pose(morph, tmp_path, fixed):
    # The base and two side walls must never become a single convex hull.
    obj = _object(dict(shape="compound", parts=[
        dict(shape="box", size=[1, .5, .1], offset=[0, 0, 0]),
        dict(shape="box", size=[.5, .1, .4], offset=[-.45, 0, .25], rotation_deg=[0, 0, 90]),
        dict(shape="box", size=[.1, .5, .4], offset=[.45, 0, .25]),
    ]))
    result = morph(obj, fixed, path=tmp_path / "asset.xml", density=123.)
    assert result["pos"] == (1, 2, 3)
    np.testing.assert_allclose(result["quat"], [2**-.5, 0, 0, -2**-.5])
    body, = ET.parse(result["file"]).findall(".//body")
    assert len(body.findall("freejoint")) == int(not fixed)
    geoms = body.findall("geom")
    assert len(geoms) == 3
    for geom, part in zip(geoms, obj["parts"]):
        assert geom.get("type") == "box" and float(geom.get("density")) == 123.
        np.testing.assert_allclose(np.fromstring(geom.get("pos"), sep=" "), part["offset"])
        np.testing.assert_allclose(np.fromstring(geom.get("size"), sep=" ")*2, part["size"])
    np.testing.assert_allclose(np.fromstring(geoms[1].get("quat"), sep=" "), [2**-.5, 0, 0, 2**-.5])


def test_mixed_assembly_uses_current_local_dimensions(morph, tmp_path):
    obj = _object(dict(shape="compound", parts=[
        dict(shape="cylinder", size=[.1, .1, .4], offset=[0, 0, 0]),
        dict(shape="sphere", size=[.2]*3, offset=[0, 0, .3]),
    ]))
    edit_geometry({"test": obj}, dict(object_id="test", factor=2.), "size")
    result = morph(obj, False, path=tmp_path / "asset.xml")
    cylinder, sphere = ET.parse(result["file"]).findall(".//geom")
    np.testing.assert_allclose(np.fromstring(cylinder.get("size"), sep=" "), [.1, .4])
    np.testing.assert_allclose(np.fromstring(sphere.get("size"), sep=" "), [.2])
    np.testing.assert_allclose(np.fromstring(sphere.get("pos"), sep=" "), [0, 0, .4])


@pytest.mark.parametrize("shape,size,volume", [
    ("box", [.4, .6, .2], .4*.6*.2),
    ("sphere", [.4]*3, 4/3*np.pi*.2**3),
    ("ellipsoid", [.4, .6, .2], 4/3*np.pi*.2*.3*.1),
    ("cylinder", [.4, .4, .6], np.pi*.2**2*.6),
    ("capsule", [.4, .4, .6], np.pi*.2**2*.2 + 4/3*np.pi*.2**3),
])
def test_mpm_particles_preserve_volume_pose_and_order(worker, shape, size, volume):
    obj = _object(dict(shape=shape, size_m=size))
    sample = worker["_sample_parts"]
    points = sample(obj, .01)
    assert len(points) * .01**3 == pytest.approx(volume, rel=.02)
    np.testing.assert_allclose(points.mean(0), obj["position"], atol=1e-10)
    local = sample(dict(obj, position=[0]*3, rotation=np.eye(3)), .01)
    np.testing.assert_allclose(local @ np.asarray(obj["rotation"]).T + obj["position"], points)


def test_mpm_union_keeps_cavity_and_does_not_double_mass(worker):
    # Two crossing beams, each 4x2x2 cells, sharing the central 2x2x2.
    obj = _object(dict(shape="compound", parts=[
        dict(shape="box", size=[.4, .2, .2], offset=[0, 0, 0]),
        dict(shape="box", size=[.4, .2, .2], offset=[0, 0, 0], rotation_deg=[0, 0, 90]),
    ]))
    sample = worker["_sample_parts"]
    points = sample(obj, .1)
    assert len(points) == len(np.unique(points, axis=0)) == 24
    local = (points - obj["position"]) @ obj["rotation"]
    assert not (np.abs(local[:, :2]) > .1).all(axis=1).any()
    obj["parts"].reverse()
    np.testing.assert_array_equal(sample(obj, .1), points)


def test_mpm_spacing_too_coarse(worker):
    obj = _object(dict(shape="compound", parts=[
        dict(shape="sphere", size=[.01]*3, offset=[x, 0, 0]) for x in (-.1, .1)
    ]))
    with pytest.raises(ValueError, match="particle-size"):
        worker["_sample_parts"](obj, .05)


def test_liquid_volume_diagnostic_retains_collapse_and_removed_frame(worker):
    history = {"water": []}
    record = worker["_record_liquid_volume"]
    record(history, {"water__F": np.eye(3)[None]})
    F = np.array([np.eye(3)*.5, np.diag([.1, .1, .1])])
    record(history, {"water__F": F})
    record(history, {"water__F": np.zeros_like(F)})
    record(history, {"water__present": False})
    assert history["water"][:3] == pytest.approx([1., (.125+.001)/2, 0.])
    assert history["water"][3] is None
