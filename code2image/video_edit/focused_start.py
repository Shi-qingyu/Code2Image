"""Initialize a local solve at a removal boundary, only when observable."""

import re
from copy import deepcopy

import numpy as np

from .cache import read


def transport_case(initial, changes, program, plan, repairs):
    """A single carried object, a removed exit barrier and a powered belt over a ramp."""
    if len(changes) != 1 or changes[0]["op"] != "remove" or program["events"]:
        return None
    gx, gy, gz = program.get("gravity", [0, 0, -9.81])
    if gx or gy or gz >= 0:
        return None
    barrier = changes[0]["object_id"]
    objects = {o["id"]: o for o in initial["objects"]}
    for pair in repairs:
        mover = pair["moving"]
        if (
            pair["anchor"] != barrier
            or mover not in objects
            or barrier not in objects
            or program["bodies"][mover].get("material") not in ("rigid", "elastic")
            or set(plan["dynamic"]) - {barrier} != {mover}
        ):
            continue
        belt = objects.get(objects[mover].get("resting_on"))
        if not belt:
            continue
        support = objects.get(belt.get("resting_on"))
        if not support or support["dynamic"] or belt["dynamic"]:
            continue

        def describes(obj, words):
            text = " ".join(str(obj.get(k, "")) for k in ("id", "description", "evidence"))
            return re.search(words, text, re.IGNORECASE)

        if (
            describes(belt, r"belt|transport surface|conveyor")
            and describes(support, r"ramp|chute|incline|slope")
            and describes(objects[barrier], r"curtain|flap|hanging strip")
        ):
            return {
                "body_id": mover,
                "barrier_id": barrier,
                "belt_id": belt["id"],
                "support_id": support["id"],
                "start_frame": changes[0]["frame_index"],
                "keyframe": pair["keyframe"],
                "anchor_frame": pair["anchor_frame"],
            }
    return None


def _at_boundary(obj, body, rows, frame, scene):
    """Back-project a short pre-edit window to the known support height."""
    name = obj["id"]
    if (
        body["solver"] != "rigid"
        or abs(body["velocity"][2]) > 0.01
        or obj.get("fill")
        or obj.get("hollow")
        or obj.get("role") == "driven"
    ):
        raise ValueError(f"{name}: deformation, flight or coupled motion needs history")
    # A freely rotating non-spherical body requires an observed orientation.
    if np.linalg.norm(body["angular_velocity"]) > 0.01 and obj["shape"] != "sphere":
        raise ValueError(f"{name}: orientation at intervention is unknown")
    samples = sorted(
        (r["frame_index"], r["center_px"])
        for r in rows
        if r["id"] == name
        and r["status"] == "visible"
        and r.get("confidence", 1.0) >= 0.4
        and frame - 6 <= r["frame_index"] < frame
    )
    if len(samples) < 3 or samples[-1][0] != frame - 1:
        raise ValueError(f"{name}: insufficient observations before removal")
    indices, centers = zip(*samples, strict=True)
    view = np.asarray(scene["view"])[:3, :3]
    eye = np.asarray(scene["camera_position"])
    xyz = np.asarray(obj["position"])
    pixels = np.c_[centers, np.ones(len(indices))]
    rays = pixels @ np.linalg.inv(scene["source_K"]).T @ view
    if np.any(np.abs(rays[:, 2]) < 0.02):
        raise ValueError(f"{name}: near-horizon ray")
    distance = (xyz[2] - eye[2]) / rays[:, 2]
    if np.any(distance <= 0):
        raise ValueError(f"{name}: invalid plane intersection")
    positions = eye + rays * distance[:, None]
    time = (np.asarray(indices) - frame) / scene["fps"]
    velocity, center = np.linalg.lstsq(np.c_[time, np.ones_like(time)], positions, rcond=None)[0]
    residual = np.linalg.norm(positions - center - time[:, None] * velocity, axis=1).max()
    if not np.isfinite([*center, *velocity, residual]).all() or residual > 0.15 * max(obj["size"]):
        raise ValueError(f"{name}: unstable observations at boundary")
    center[2], velocity[2] = xyz[2], 0.0
    obj["position"], body["velocity"] = center.tolist(), velocity.tolist()
    obj["depth"] = float(np.linalg.norm(center - eye))
    return {
        "object_id": name,
        "frames": list(indices),
        "position_m": center.tolist(),
        "velocity_m_s": velocity.tolist(),
        "max_residual_m": float(residual),
    }


def restart(source, scene, program, changes, schedule):
    """Either restart every surviving actor together or retain the original solver schedule."""

    def keep(reason):
        return scene, program, schedule, {"start_frame": 0, "reason": reason}

    if not schedule:
        return keep("initial state")
    start = schedule[0]["frame_index"]
    if program["events"] or any(
        e["op"] != "remove" or e["frame_index"] != start for e in [*changes, *schedule]
    ):
        return keep("mixed or scheduled actions need history")
    gone = {e["object_id"] for e in schedule}
    if gone != {c["object_id"] for c in changes} or not 0 < start < scene["frames"]:
        return keep("inconsistent removal boundary")
    new, prog = deepcopy((scene, program))
    new["objects"] = [o for o in new["objects"] if o["id"] not in gone]
    prog["bodies"] = {k: b for k, b in prog["bodies"].items() if k not in gone}
    fixed = {k for k, b in prog["bodies"].items() if b["fixed"]}
    if not fixed:
        return keep("no fixed reference")
    supports = {o["id"]: o for o in new["objects"] if o["id"] in fixed}
    rows = read(source / "tracks.json")["tracks"]
    estimates = []
    for obj in new["objects"]:
        if not obj["dynamic"]:
            continue
        if obj.get("resting_on") not in fixed:
            return keep("support is moving, removed or unknown")
        support = supports[obj["resting_on"]]
        if (
            support["shape"] not in ("plane", "box", "mesh")
            or np.asarray(support.get("rotation", np.eye(3)))[2, 2] < 0.99999
            or support.get("hollow")
            or support.get("cavity")
        ):
            return keep("support surface is not reliably level")
        try:
            estimates.append(_at_boundary(obj, prog["bodies"][obj["id"]], rows, start, scene))
        except (ValueError, np.linalg.LinAlgError) as exc:
            return keep(str(exc))
    new["frames"] -= start
    return new, prog, [], {"start_frame": start, "removed": sorted(gone), "observations": estimates}
