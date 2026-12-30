import json

import pytest

from code2image.mspr.diagnostics import metrics


def _row(folder, objects, measured, *, attempts=(), issues=(), fallback=False):
    bindings = {o["object_id"]: {"gaussians": 25} for o in objects}
    report = dict(metrics=measured, frames=96, fps=24, bindings=bindings,
                  issues=[dict(category=k) for k in issues])
    trace = dict(attempts=attempts, fallback=fallback)
    for name, data in [("model", dict(objects=objects)), ("simulation", report), ("trace", trace)]:
        (folder / f"{name}.json").write_text(json.dumps(data), encoding="utf-8")
    return metrics(folder)


def test_mixed_proxies_and_final_issues(tmp_path):
    objects = [
        dict(object_id="a", physical_proxy=dict(type="elastic_beam", geometry=dict(segments=30))),
        dict(object_id="b", physical_proxy=dict(type="attached_mass"), clone_from="prototype"),
        dict(object_id="c", physical_proxy=dict(type="translation")),
    ]
    measured = dict(a=dict(peak_displacement_m=.03, max_strain=.01, max_anchor_drift_m=0.,
                           max_relative_energy_increase=0.),
                    b=dict(mass_kg=.01), c=dict(peak_displacement_m=.1))
    row = _row(tmp_path, objects, measured, issues=["physical", "geometry", "physical"],
               attempts=[dict(round=0, executable=True, issues=[dict(category="instruction")])])
    assert row["proxies"] == "attached_mass,elastic_beam,translation"
    assert (row["object_count"], row["clone_count"], row["gaussians"], row["dof"]) == (3, 1, 75, 63)
    assert not row["first_pass"] and not row["no_motion"]
    assert row["issue_types"] == "geometry,physical"
    assert row["peak_displacement_m"] == .1 and row["max_strain"] == .01
    assert row["max_anchor_drift_m"] == row["max_relative_energy_increase"] == 0.


def test_executable_preview_can_be_motionless(tmp_path):
    objects = [dict(object_id="a", physical_proxy=dict(type="translation"))]
    first = dict(round=0, executable=True, issues=[])
    row = _row(tmp_path, objects, dict(a=dict(peak_displacement_m=0.)), attempts=[first])
    assert row["first_pass"] and row["no_motion"]
    assert row["issue_types"] == "" and row["max_strain"] is None
    with pytest.raises(ValueError, match="peak_displacement_m"):
        _row(tmp_path, objects, dict(a=dict(peak_displacement_m=-1.)))


def test_held_preload_and_fixed_fallback(tmp_path):
    spec = dict(object_id="a", physical_proxy=dict(type="elastic_beam", geometry=dict(segments=2)),
                intervention=[dict(type="prescribed_displacement", initial_preload=True)])
    row = _row(tmp_path, [spec], dict(a=dict(peak_displacement_m=.01, release_time_s=None)))
    assert row["no_motion"]
    fixed = dict(object_id="a", physical_proxy=dict(type="fixed"))
    row = _row(tmp_path, [fixed], dict(a=dict(peak_displacement_m=0.)), fallback=True,
               issues=["instruction"])
    assert row["dof"] == 0 and not row["first_pass"] and not row["no_motion"]
    assert row["issue_types"] == "instruction"
