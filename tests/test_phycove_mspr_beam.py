import json
import math

import numpy as np
import pytest

from code2image.mspr.beam import solve


def beam(clamp="left_end", damping=0.02, release=0.3):
    end = "right_end" if clamp == "left_end" else "left_end"
    return dict(
        object_id="specimen",
        visual_asset="specimen.glb",
        physical_proxy=dict(
            type="elastic_beam",
            geometry=dict(length=.30, width=.03, thickness=.002, segments=30),
            material=dict(type="plastic", young_modulus=2.5e9, density=1100, damping_ratio=damping),
        ),
        constraints=[dict(type="clamped", region=clamp)],
        intervention=[
            dict(type="prescribed_displacement", region=end, displacement=[0, 0, -.03], duration=release),
            dict(type="release", region=end, time=release),
        ],
        binding="beam_skinning",
    )


def test_beam_response_and_fractional_release():
    motion, m = solve(beam(), 96, 24)
    assert motion.shape == (96, 31, 7)
    np.testing.assert_allclose(motion[:8, -1, 2], -.015 * (1-np.cos(np.pi*np.arange(8)/7.2)), atol=1e-12)
    assert motion[9, -1, 2] > 0
    np.testing.assert_allclose(motion[:, 0, :6], 0)
    np.testing.assert_allclose(np.linalg.norm(motion[:, :, 3:], axis=2), 1.)
    assert m["max_anchor_drift_m"] == 0
    assert 0 < m["max_strain"] < .012
    assert 0 < m["energy_final_to_peak"] < .01
    assert m["max_relative_energy_increase"] <= 1e-12
    fine, _ = solve(beam(), 480, 120)
    np.testing.assert_allclose(fine[::5], motion, atol=1e-11)
    np.testing.assert_allclose(fine[36, -1, 4], math.sin(.5 * math.atan(.15)), atol=1e-11)
    np.testing.assert_allclose(fine[36, -1, 2], -.03, atol=1e-11)
    json.dumps(m, allow_nan=False)


def test_beam_closed_form_solution_and_scaling():
    spec = beam(damping=0)
    spec["intervention"][0]["initial_preload"] = True
    motion, m = solve(spec, 96, 24)
    inertia = .03 * .002**3 / 12
    EI = 2.5e9 * inertia
    f = 1.8751040687**2 * math.sqrt(EI/(1100*.03*.002*.3**4)) / (2*math.pi)
    assert m["first_frequency_hz"] == pytest.approx(f, rel=1e-6)
    np.testing.assert_allclose(m["energy_j"], .5 * (3*EI/.3**3) * .03**2, rtol=1e-7)
    z = np.linspace(0, 1, 31)
    np.testing.assert_allclose(motion[0, :, 2], -.03*z*z*(3-z)/2, atol=1e-12)
    spec["physical_proxy"]["material"]["young_modulus"] *= 4
    _, m2 = solve(spec, 3, 24)
    assert m2["first_frequency_hz"] == pytest.approx(2*f, rel=1e-6)


def test_beam_zero_duration_and_delayed_release():
    spec = beam()
    spec["intervention"][0]["duration"] = 0
    response, _ = solve(spec, 12, 24)
    np.testing.assert_allclose(response[:8, -1, 2], -.03, atol=1e-12)
    spec = beam()
    spec["intervention"].pop()
    actual, m = solve(spec, 12, 24)
    np.testing.assert_allclose(actual[8:], response[8:], atol=1e-12)
    assert m["release_time_s"] == .3


def test_beam_reverse_clamp():
    a, _ = solve(beam("left_end"), 16, 24)
    b, _ = solve(beam("right_end"), 16, 24)
    np.testing.assert_allclose(a[:, :, 0], .3 - b[:, ::-1, 0], atol=1e-15)
    np.testing.assert_allclose(a[:, :, 2], b[:, ::-1, 2])
    np.testing.assert_allclose(a[:, :, 4], -b[:, ::-1, 4])


def test_beam_force_and_mass():
    spec = beam()
    spec["intervention"] = [dict(type="force", region="right_end", vector=[0, 0, -.03],
                                 time=.1, duration=.15)]
    motion, m = solve(spec, 96, 24)
    np.testing.assert_allclose(motion[:3, :, 2], 0)
    assert motion[3, -1, 2] < 0
    assert np.all(np.diff(m["energy_j"][6:]) <= 1e-12)
    spec["intervention"].append(dict(type="point_mass", time=.5, region="right_end", mass=.01))
    loaded, loaded_m = solve(spec, 96, 24)
    assert loaded_m["final_first_frequency_hz"] < m["first_frequency_hz"]
    assert loaded_m["tip_mass_kg"] == .01
    np.testing.assert_allclose(loaded[:13], motion[:13], atol=1e-10)
    assert not np.allclose(loaded[13:], motion[13:])
    assert np.all(np.diff(loaded_m["energy_j"][6:]) <= 1e-12)


def test_beam_static_and_validation():
    spec = beam()
    spec["intervention"] = []
    motion, m = solve(spec, 10, 24)
    assert np.all(motion[:, :, 2] == 0)
    assert m["energy_final_to_peak"] is None
    spec["intervention"] = [dict(type="force", vector=[0, .005, 0])]
    with pytest.raises(ValueError, match="local Z"):
        solve(spec, 10, 24)
    spec["intervention"] = [dict(type="release", time=.1)]
    with pytest.raises(ValueError, match="release"):
        solve(spec, 10, 24)
    spec["physical_proxy"]["geometry"]["length"] = -1
    with pytest.raises(ValueError, match="length"):
        solve(spec, 10, 24)


def test_beam_attached_mass_position_and_clamp_orientation():
    frequencies = []
    for u in (0., .025, .25, .5, .75, 1.):
        left, right = beam(), beam("right_end")
        left["physical_proxy"]["attached_masses"] = [dict(u=u, mass=.006)]
        right["physical_proxy"]["attached_masses"] = [dict(u=1-u, mass=.006)]
        a, m = solve(left, 16, 24)
        b, mirrored = solve(right, 16, 24)
        assert m["attached_mass_kg"] == .006
        assert m["tip_mass_kg"] == 0
        assert m["first_frequency_hz"] == pytest.approx(mirrored["first_frequency_hz"])
        np.testing.assert_allclose(a[:, :, 2], b[:, ::-1, 2], atol=1e-8)
        frequencies.append(m["first_frequency_hz"])
    assert all(a > b for a, b in zip(frequencies, frequencies[1:]))
    bare = beam()
    _, baseline = solve(bare, 1, 24)
    assert baseline["first_frequency_hz"] == pytest.approx(frequencies[0])
    bare["physical_proxy"]["tip_mass"] = .006
    _, tip = solve(bare, 1, 24)
    assert tip["first_frequency_hz"] == pytest.approx(frequencies[-1])


def test_beam_attached_mass_hermite_and_validation():
    # A single element leaves only the free-end DOFs. An interior point mass
    # contributes both a translational term and coupling to the tip slope.
    from code2image.mspr.beam import _attach_masses

    M = np.zeros((2, 2))
    total = _attach_masses(M, [dict(u=.5, mass=.006), dict(u=1., mass=.001)], .3, False)
    h = np.array([.5, -.3/8])
    np.testing.assert_allclose(M, .006 * np.outer(h, h) + np.diag([.001, 0.]))
    assert total == pytest.approx(.007)
    for invalid in [dict(u=-.01, mass=.006), dict(u=1.1, mass=.006), dict(u=.5, mass=0)]:
        spec = beam()
        spec["physical_proxy"]["attached_masses"] = [invalid]
        with pytest.raises(ValueError):
            solve(spec, 1, 24)


def test_timed_attachment_within_imposed_ramp_preserves_momentum():
    spec = beam()
    proxy = spec["physical_proxy"]
    proxy["geometry"]["segments"] = 1
    proxy["attached_masses"] = [dict(u=.5, mass=.006, time=.15)]
    motion, m = solve(spec, 15, 20)
    # Halfway through the ramp, q and v are prescribed before impact. Check
    # post-impact KE against the original momentum and updated mass matrix.
    L = .3
    M = 1100*.03*.002*L/420 * np.array([[156, -22*L], [-22*L, 4*L**2]])
    K = .05/L**3 * np.array([[12, -6*L], [-6*L, 4*L**2]])
    h = np.array([.5, -L/8])
    loaded = M + .006 * np.outer(h, h)
    initial = np.array([-.03, -.15])
    q, v = initial/2, initial*math.pi/.6
    p = M @ v
    assert motion[3, -1, 2] == pytest.approx(-.015)
    assert m["energy_j"][3] == pytest.approx(.5 * (p @ np.linalg.solve(loaded, p) + q @ K @ q))
    proxy["attached_masses"][0]["time"] = 0
    static, _ = solve(spec, 15, 20)
    np.testing.assert_allclose(motion[6:], static[6:], atol=1e-12)


def test_timed_attachment_at_fractional_time_and_mass_accounting():
    spec = beam(damping=0)
    bare, m0 = solve(spec, 20, 24)
    proxy = spec["physical_proxy"]
    proxy["attached_masses"] = [dict(u=.65, mass=.006, time=.487),
                                dict(u=.3, mass=.001, time=.487),
                                dict(u=.8, mass=.001, time=.9)]
    motion, m = solve(spec, 20, 24)
    np.testing.assert_allclose(motion[:12], bare[:12], atol=1e-12)
    assert m["first_frequency_hz"] == m0["first_frequency_hz"]
    assert m["final_first_frequency_hz"] < m["first_frequency_hz"]
    assert m["attached_mass_kg"] == pytest.approx(.007)
    assert m["energy_j"][12] < m["energy_j"][11]
    assert m["max_relative_energy_increase"] < 1e-10
    assert not np.allclose(motion[12:], bare[12:])
    fine, _ = solve(spec, 40, 48)
    np.testing.assert_allclose(motion, fine[::2], atol=1e-10)
    proxy["attached_masses"][0]["time"] = -.05
    with pytest.raises(ValueError, match="time"):
        solve(spec, 20, 24)


def test_timed_attachment_at_free_end_matches_tip_intervention():
    spec = beam("right_end")
    spec["physical_proxy"]["attached_masses"] = [dict(u=0, mass=.006, time=.44)]
    loaded, _ = solve(spec, 20, 24)
    tip = beam("right_end")
    tip["intervention"].append(dict(type="point_mass", region="left_end", mass=.006, time=.44))
    expected, _ = solve(tip, 20, 24)
    np.testing.assert_allclose(loaded, expected, atol=1e-12)
