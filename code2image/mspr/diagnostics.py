"""Summarize one MSPR run from JSON. These checks cannot certify edit semantics."""

import json
import math
from pathlib import Path


def _moves(obj, measured, report):
    """Detect recorded motion above 1 nm, excluding a static initial deflection."""
    if measured["peak_displacement_m"] <= 1e-9 or report["frames"] < 2:
        return False
    if obj["physical_proxy"]["type"] == "elastic_beam":
        for action in obj.get("intervention", []):
            if action["type"] == "prescribed_displacement" and (
                action.get("initial_preload") or not action.get("duration")
            ):
                release = measured["release_time_s"]
                return release is not None and release < (report["frames"] - 1) / report["fps"]
    return True


def metrics(folder: Path) -> dict:
    """Return one flat CSV row. Issue categories refer to the final simulation."""
    def read(name):
        return json.loads((folder / name).read_text(encoding="utf-8"))

    objects = read("model.json")["objects"]
    report = read("simulation.json")
    trace = read("trace.json")
    first = next(iter(trace["attempts"]), {})
    measured = report["metrics"]

    def peak(field):
        values = [m[field] for m in measured.values() if field in m]
        if any(not math.isfinite(x) or x < 0 for x in values):
            raise ValueError(f"Invalid simulation metric {field}")
        return max(values, default=None)

    types = set()
    dof = 0
    moving = False
    for obj in objects:
        proxy = obj["physical_proxy"]
        kind = proxy["type"]
        types.add(kind)
        if kind in ("elastic_beam", "translation"):
            dof += 2 * proxy["geometry"]["segments"] if kind == "elastic_beam" else 3
            moving |= _moves(obj, measured[obj["object_id"]], report)

    return {
        "proxies": ",".join(sorted(types)),
        "dof": dof,
        "gaussians": sum(b["gaussians"] for b in report["bindings"].values()),
        "object_count": len(objects),
        "clone_count": sum("clone_from" in o for o in objects),
        "first_pass": (not trace["fallback"] and first.get("round") == 0
                       and first.get("executable") is True and first.get("issues") == []),
        "no_motion": dof > 0 and not moving,
        "issue_types": ",".join(sorted({issue["category"] for issue in report["issues"]})),
        "max_strain": peak("max_strain"),
        "max_anchor_drift_m": peak("max_anchor_drift_m"),
        "peak_displacement_m": peak("peak_displacement_m"),
        "max_relative_energy_increase": peak("max_relative_energy_increase"),
    }
