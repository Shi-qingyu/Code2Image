"""Compile the declarative proxy subset, simulate it, and check observable invariants."""

import math
import re

import numpy as np

from . import beam

BINDINGS = {
    "elastic_beam": "beam_skinning",
    "fixed": "rigid",
    "translation": "rigid",
    "attached_mass": "beam_rigid",
}


def vector(value):
    if (not isinstance(value, list) or len(value) != 3 or
            any(type(x) not in (int, float) or not math.isfinite(x) for x in value)):
        raise ValueError("Expected three finite coordinates")
    return np.array(value, dtype=float)


def _keys(row, keys):
    if not isinstance(row, dict) or row.keys() - set(keys.split()):
        raise ValueError(f"Only these fields are supported: {keys}")


def _validate(spec, assets, last, fps):
    _keys(spec, "object_id visual_asset physical_proxy constraints intervention binding clone_from")
    name = spec["object_id"]
    if not isinstance(name, str) or not re.fullmatch("[a-zA-Z][a-zA-Z0-9_-]{0,47}", name) or "__" in name:
        raise ValueError("Use a short alphanumeric object_id")
    original = spec.get("clone_from", name)
    if original not in assets or ("clone_from" in spec and name in assets):
        raise ValueError("An existing object must use its own ID. A clone needs a fresh ID and a source ID.")
    if spec.get("visual_asset", assets[original]) != assets[original]:
        raise ValueError(f"Wrong visual asset for {original}")
    proxy = spec["physical_proxy"]
    kind = proxy["type"]
    if kind not in BINDINGS or spec.get("binding") != BINDINGS[kind]:
        raise ValueError(f"Supported physical proxies and bindings: {BINDINGS}")
    if kind == "elastic_beam":
        _keys(proxy, "type geometry material tip_mass")
        _keys(proxy["geometry"], "length width thickness segments")
        _keys(proxy["material"], "type young_modulus density damping_ratio")
        segments = proxy["geometry"]["segments"]
        if type(segments) is not int or not 1 <= segments <= 128:
            raise ValueError("Use 1..128 beam segments")
        if "tip_mass" in proxy:
            beam._number(proxy["tip_mass"], "tip_mass")
        for constraint in spec["constraints"]:
            _keys(constraint, "type region")
    elif spec.get("constraints"):
        raise ValueError("Explicit clamps apply to beams only")
    elif kind == "attached_mass":
        _keys(proxy, "type parent mass u offset_m time")
        if beam._number(proxy.get("time", 0), "attachment time") > last:
            raise ValueError("Attachment after the last sample")
        if beam._number(proxy["u"], "u") > 1:
            raise ValueError("Attachment u is in [0,1] from left to right")
        beam._number(proxy["mass"], "mass", positive=True)
        vector(proxy["offset_m"])
    elif kind == "translation":
        _keys(proxy, "type mass velocity_m_s position_m")
        beam._number(proxy["mass"], "mass", positive=True)
        vector(proxy.get("velocity_m_s", [0, 0, 0]))
    else:
        _keys(proxy, "type position_m")
    if "position_m" in proxy:
        vector(proxy["position_m"])
    elif "clone_from" in spec and kind != "attached_mass":
        raise ValueError("A free clone needs position_m. Cloned beams are unsupported.")
    actions = spec.get("intervention", [])
    if not isinstance(actions, list) or len(actions) > 32:
        raise ValueError("Expected at most 32 interventions")
    if kind == "fixed" and actions:
        action = actions[0]
        _keys(action, "type frame_index")
        if (len(actions) != 1 or action.get("type") != "remove"
                or "clone_from" in spec or "position_m" in proxy):
            raise ValueError("Only one remove action on an unmodified source object is supported for fixed")
        index = action.get("frame_index")
        if type(index) is not int or index < 0 or index / fps > last:
            raise ValueError("remove needs a zero-based integer frame_index inside the clip")
        return
    for action in actions:
        allowed = {"force": "type time duration vector"}
        if kind == "elastic_beam":
            allowed.update(force="type region time duration vector",
                           prescribed_displacement="type region time duration displacement initial_preload",
                           release="type time region", point_mass="type region time mass")
        if kind not in ("elastic_beam", "translation") or action["type"] not in allowed:
            raise ValueError(f"Unsupported intervention for {kind}")
        _keys(action, allowed[action["type"]])
        start = beam._number(action.get("time", 0), "time")
        if start > last:
            raise ValueError(f"Intervention after the last sample at {last:.4f} s")
        if action["type"] == "force":
            vector(action["vector"])
            if "duration" in action:
                beam._number(action["duration"], "duration", positive=True)


def compile_plan(raw, assets, last, *, fps=24):
    if isinstance(raw, dict) and "object_id" in raw:
        raw = {"objects": [raw]}
    _keys(raw, "objects assumptions unresolved")
    objects = raw["objects"]
    if not isinstance(objects, list) or not 1 <= len(objects) <= 16:
        raise ValueError("Expected 1..16 objects")
    for key in ("assumptions", "unresolved"):
        if not isinstance(raw.get(key, []), list) or not all(isinstance(x, str) for x in raw.get(key, [])):
            raise ValueError(f"{key} must be an array of strings")
    index = {}
    for row in objects:
        _validate(row, assets, last, fps)
        if row["object_id"] in index:
            raise ValueError("Duplicate object_id")
        index[row["object_id"]] = row["physical_proxy"]["type"]
    for row in objects:
        proxy = row["physical_proxy"]
        if proxy["type"] == "attached_mass" and index.get(proxy["parent"]) != "elastic_beam":
            raise ValueError("attached_mass requires an elastic_beam parent")
    return raw


def removal_frames(plan):
    """First frame without each removed source object, in zero-based clip time."""
    return {obj["object_id"]: action["frame_index"] for obj in plan["objects"]
            for action in obj.get("intervention", []) if action["type"] == "remove"}


def _translation(spec, frames, fps):
    """Integrate piecewise constant world-space force exactly, including fractional times."""
    p = spec["physical_proxy"]
    motion = np.zeros((frames, 1, 7))
    motion[..., 6] = 1.
    if p["type"] == "translation":
        t = np.arange(frames)[:, None] / fps
        motion[:, 0, :3] = t * vector(p.get("velocity_m_s", [0, 0, 0]))
        for action in spec.get("intervention", []):
            dt = np.maximum(0, t - action.get("time", 0))
            tail = np.maximum(0, dt - action.get("duration", math.inf))
            motion[:, 0, :3] += .5 * (dt**2 - tail**2) * vector(action["vector"]) / p["mass"]
    return motion, dict(model=p["type"], peak_displacement_m=float(np.linalg.norm(motion[:, 0, :3], axis=1).max()))


def run_simulation(plan, frames, fps):
    """One deterministic run. Each attached object contributes inertia exactly once."""
    objects = {s["object_id"]: s for s in plan["objects"]}
    motions, metrics = {}, {}
    for name, spec in objects.items():
        p = spec["physical_proxy"]
        if p["type"] == "attached_mass":
            continue
        if p["type"] == "elastic_beam":
            loads = [dict(mass=q["mass"], u=q["u"], time=q.get("time", 0)) for obj in objects.values()
                     if (q := obj["physical_proxy"]).get("parent") == name]
            proxy = dict(p, attached_masses=loads)
            motion, measured = beam.solve(dict(spec, physical_proxy=proxy), frames, fps)
        else:
            motion, measured = _translation(spec, frames, fps)
        if not np.isfinite(motion).all():
            raise ValueError("Non-finite node transform")
        motions[name], metrics[name] = motion, measured
    for name, spec in objects.items():
        p = spec["physical_proxy"]
        if p["type"] == "attached_mass":
            parent = p["parent"]
            nodes = motions[parent]
            x = p["u"] * (nodes.shape[1]-1)
            j = min(int(x), nodes.shape[1]-2)
            frame = (1 - (x-j))*nodes[:, j] + (x-j)*nodes[:, j+1]
            frame[:, 3:] /= np.linalg.norm(frame[:, 3:], axis=1, keepdims=True)
            motions[name] = frame[:, None, :]
            metrics[name] = dict(model="attached_mass", parent=parent, mass_kg=p["mass"])
    return motions, metrics


def verify_simulation(plan, motions, metrics, fps, grounding):
    """Checks on the simulated quantities alone cannot certify the natural-language edit."""
    issues = []

    def flag(kind, name, detail):
        issues.append(dict(category=kind, object_id=name, detail=detail))

    objects = {s["object_id"]: s for s in plan["objects"]}
    targets = {o["id"] for o in grounding.get("objects", []) if "target" in o.get("roles", [])}
    prototypes = {o["id"] for o in grounding.get("objects", []) if "prototype" in o.get("roles", [])}
    copies = {s["clone_from"] for s in objects.values() if "clone_from" in s}
    removed = removal_frames(plan)
    if targets:
        for name in sorted(removed.keys() - targets):
            flag("instruction", name, "Removal must apply to a grounded target")
    # Match the explicit timing convention used by the dataset and video_edit.editor.
    timed = re.match(r"\s*From frame (\d+) onwards,?\s+(remove|delete)\b",
                     grounding.get("instruction", ""), re.I)
    if timed:
        first = int(timed[1]) - 1
        if not removed or targets - removed.keys() or any(i != first for i in removed.values()):
            flag("instruction", None, f"Use remove with frame_index {first} on every requested source target")
    if grounding.get("new_object") and (not copies or (prototypes and not copies & prototypes)):
        flag("instruction", None, "Missing addition from the grounded prototype")
    if grounding.get("new_object") is False and copies:
        flag("instruction", None, "Unexpected addition")
    for name in sorted(targets - objects.keys() - copies):
        flag("instruction", name, "Grounded target is missing")
    for reason in plan.get("unresolved", []):
        flag("instruction", None, reason)
    for name, spec in objects.items():
        p, m, pose = spec["physical_proxy"], metrics[name], motions[name]
        if not np.isfinite(pose).all() or not np.allclose(np.linalg.norm(pose[..., 3:], axis=-1), 1):
            flag("numerical", name, "Non-finite transform or non-unit rotation")
        if p["type"] != "elastic_beam":
            continue
        g = p["geometry"]
        if pose.shape[1] != g["segments"] + 1 or np.any(np.diff(pose[..., 0], axis=1) <= 0):
            flag("geometry", name, "Broken node ordering or connectivity")
        if m["max_strain"] > .02 or m["peak_displacement_m"] > .15 * g["length"]:
            flag("geometry", name, "Excess segment stretch or deflection outside linear beam regime")
        if g["thickness"] * 10 > g["length"] or g["width"] >= g["length"]:
            flag("geometry", name, "Geometry does not support a slender beam approximation")
        if m["max_anchor_drift_m"] > 1e-6:
            flag("physical", name, "Clamped end moved")
        if m["max_relative_energy_increase"] > 1e-6:
            flag("numerical", name, "Unforced mechanical energy increased")
        if max(m["first_frequency_hz"], m["final_first_frequency_hz"]) >= fps / 2:
            flag("numerical", name, "First mode above output Nyquist limit. Recheck scale and material.")
        release = m["release_time_s"]
        if release is not None and release >= (len(pose)-1) / fps:
            flag("instruction", name, "No post-release frames")
        if release is not None and m["damping_ratio"] and not any(
                a["type"] == "force" for a in spec.get("intervention", [])):
            free = m["energy_j"][math.ceil(release * fps):]
            if len(free) > 1 and free[0] > 0 and free[-1] >= free[0]:
                flag("physical", name, "No energy decay after release")
    return issues
