"""Compile typed object edits into an independent rigid and MPM simulation."""

from copy import deepcopy
import math
import re

from ..genesis_program import ACTIVE_FIELDS, MATERIAL_FIELDS, compile_program, number, vector
from .physics import serialize_program


def _fields(row, expected):
    if not isinstance(row, dict) or set(row) != set(expected.split()):
        raise ValueError(f"Expected exactly {expected}")


def _id(name):
    if not (isinstance(name, str) and re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,47}", name)
            and "__" not in name):
        raise ValueError(f"Invalid object ID {name!r}")
    return name


def _distance(a, b):
    """Signed clearance for Genesis primitives at their initial orientation."""
    if b["shape"] == "plane":
        return a["position"][2] - a["size"][2] / 2 - b["position"][2]
    if a["shape"] == "sphere" and b["shape"] == "sphere":
        return math.dist(a["position"], b["position"]) - (a["size"][0] + b["size"][0]) / 2
    if b["shape"] == "sphere":
        a, b = b, a
    # For meshes, conservatively reject overlapping bounding boxes.
    gaps = [abs(x - y) - w / 2 for x, y, w in zip(a["position"], b["position"], b["size"])]
    if a["shape"] == "sphere":
        return math.hypot(*(max(0, g) for g in gaps)) - a["size"][0] / 2
    return max(g - w / 2 for g, w in zip(gaps, a["size"]))


def _clone(edit, objects, bodies):
    name, template = edit["object_id"], _id(edit.get("clone_from"))
    location = "midpoint" if "midpoint" in edit else "position"
    _fields(edit, f"op object_id frame_index clone_from {location}")
    if edit["frame_index"] or name in objects or template not in objects:
        raise ValueError("add requires a new ID, existing template and frame_index 0")
    if bodies[template]["fixed"] or not objects[template].get("asset"):
        raise ValueError("Only a reconstructed dynamic body can be cloned")
    if location == "midpoint":
        pair = edit["midpoint"]
        if (not isinstance(pair, list) or len(pair) != 2 or pair[0] == pair[1]
                or any(_id(k) not in objects for k in pair)):
            raise ValueError("midpoint requires two distinct existing object IDs")
        a, b = (objects[k]["position"] for k in pair)
        position = [(x + y) / 2 for x, y in zip(a, b)]
    else:
        position = vector(edit["position"], "position (m)")
    clone = dict(deepcopy(objects[template]), id=name, position=position, resting_on=None)
    # The reused asset does not inherit a source observation or prior contact chain.
    for key in ("bbox_2d", "depth", "contact_candidates", "first_seen", "keyframe", "fill"):
        clone.pop(key, None)
    for key, obj in objects.items():
        clearance = _distance(clone, obj)
        if clearance < -1e-5:
            raise ValueError(f"New object {name} penetrates {key} by {-clearance:g} m")
        if clearance <= 1e-5 and obj["position"][2] < position[2]:
            clone["resting_on"] = key
    body = dict(deepcopy(bodies[template]), velocity=[0., 0., 0.], angular_velocity=[0., 0., 0.])
    return clone, body


def _value(edit, body, before):
    prop = edit["property"]
    scale = edit["op"] == "scale"
    _fields(edit, "op object_id frame_index property " + ("factor" if scale else "value"))
    if scale:
        factor = number(edit["factor"], "factor", 0)
    if prop == "initial_velocity":
        if edit["frame_index"] or body["fixed"]:
            raise ValueError("Only dynamic bodies can change initial_velocity at frame_index 0")
        value = [v * factor for v in before] if scale else edit["value"]
        return vector(value, "initial_velocity (m/s)")
    if prop not in ACTIVE_FIELDS[body["material"]] or (
            prop == "density" and body["material"] == "rigid") or (prop == "mass" and body["fixed"]):
        raise ValueError(f"Unsupported {body['solver']} {body['material']} property {prop}")
    if scale and before is None:
        raise ValueError("Relative mass requires a measured or explicit source mass")
    value = before * factor if scale else edit["value"]
    return number(value, prop, *MATERIAL_FIELDS[prop][1:])


def _append(edit, scene, program):
    _fields(edit, "op object_id code")
    code = edit["code"]
    if not isinstance(code, str):
        raise ValueError("append_event requires a single at or on_contact statement")
    source = serialize_program(program)
    candidate = compile_program(source + "\n" + code, scene)
    if (len(candidate["events"]) != len(program["events"]) + 1
            or candidate["events"][-1]["target"] != edit["object_id"]):
        raise ValueError("Append exactly one event for the specified object")
    event = candidate["events"][-1]
    if event in program["events"]:
        raise ValueError("Duplicate event")
    program["events"].append(event)
    return event


def _references(event, name):
    return event["target"] == name or name in (event["contact"] or [])[:2]


def apply_patch(scene, program, patch, *, masses=None):
    """Keep the input frozen. Later operations stay in a separate solver schedule."""
    _fields(patch, "schema_version edits")
    edits = patch["edits"]
    if (type(patch["schema_version"]) is not int or patch["schema_version"] != 1
            or not isinstance(edits, list) or len(edits) > 64):
        raise ValueError("Expected schema_version 1 and up to 64 edits")
    scene, program = deepcopy((scene, program))
    objects = {o["id"]: o for o in scene["objects"]}
    bodies = program["bodies"]
    if len(objects) != len(scene["objects"]) or set(objects) != set(bodies):
        raise ValueError("Source object IDs and body definitions must match exactly")
    sources = set(objects)
    timeline, changes, dropped = [], [], []
    pending, assigned, removed = {}, set(), set()
    previous_frame = 0
    for edit in edits:
        if not isinstance(edit, dict):
            raise ValueError("Each edit must be an object")
        name, op = _id(edit.get("object_id")), edit.get("op")
        if name in removed or (op != "add" and name not in objects):
            raise ValueError(f"Unknown or already removed object {name}")
        if op == "append_event":
            event = _append(edit, scene, program)
            if any(_references(event, k) for k in removed):
                raise ValueError("Cannot attach an event to a removed object")
            time = event["time"]
            i = None if time is None else math.ceil(time * scene["fps"] - 1e-9)
            changes.append(dict(op=op, object_id=name, property="event", frame_index=i,
                                before=None, after=event))
            continue
        i = edit.get("frame_index")
        if type(i) is not int or not previous_frame <= i < scene["frames"]:
            raise ValueError("Use chronological zero-based integer frame_index values")
        previous_frame = i
        change = dict(op=op, object_id=name, frame_index=i)
        if op == "add":
            clone, body = _clone(edit, objects, bodies)
            objects[name], bodies[name] = clone, body
            changes.append(dict(change, property="presence", before=False, after=True,
                                clone_from=edit["clone_from"], position=clone["position"]))
        elif op == "remove":
            _fields(edit, "op object_id frame_index")
            if name not in sources or any(c["object_id"] == name and c["frame_index"] == i for c in changes):
                raise ValueError("Cannot combine removal with another edit to this object at this frame")
            removed.add(name)
            if i:
                timeline.append(change)
            else:
                del objects[name], bodies[name]
                for other in objects.values():
                    if other.get("fill", {}).get("container") == name:
                        del other["fill"]
                    if other.get("resting_on") == name:
                        other["resting_on"] = None
                    if "contact_candidates" in other:
                        other["contact_candidates"] = [v for v in other["contact_candidates"] if v != name]
                if "constraints" in scene:
                    scene["constraints"] = [c for c in scene["constraints"]
                                            if name not in c.get("pair", [])]
                keep = []
                for event in program["events"]:
                    (dropped if _references(event, name) else keep).append(event)
                program["events"] = keep
            changes.append(dict(change, property="presence", before=True, after=False))
        elif op in ("scale", "set"):
            prop = edit.get("property")
            if prop != "initial_velocity" and prop not in MATERIAL_FIELDS:
                raise ValueError(f"Unknown property {prop!r}")
            if (name, prop, i) in assigned:
                raise ValueError("Conflicting edits to the same field and frame")
            assigned.add((name, prop, i))
            field = "velocity" if prop == "initial_velocity" else prop
            body = bodies[name]
            before = pending.get((name, prop), body.get(field))
            if prop == "mass" and before is None:
                before = (masses or {}).get(name)
            after = _value(edit, body, before)
            if i:
                timeline.append(dict(change, op="set", property=prop, value=after))
            else:
                body[field] = after
            pending[name, prop] = after
            changes.append(dict(change, property=prop, before=before, after=after))
        else:
            raise ValueError(f"Unsupported operation {op!r}")
    scene["objects"] = list(objects.values())
    if not objects:
        raise ValueError("No objects left in the scene")
    if compile_program(serialize_program(program), scene) != program:
        raise ValueError("Edited program does not survive the compiler round trip")
    return scene, program, timeline, dict(schema_version=1, changes=changes, dropped_events=dropped)
