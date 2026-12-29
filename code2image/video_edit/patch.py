"""Compile typed object edits into an independent rigid and MPM simulation."""

from copy import deepcopy
import math
import re

import numpy as np

from ..genesis_program import ACTIVE_FIELDS, MATERIAL_FIELDS, compile_program, number, vector
from . import primitives
from .asset_edits import edit_geometry
from .direct import decode_body
from .physics import serialize_program


_VELOCITIES = {"initial_velocity": "velocity", "initial_angular_velocity": "angular_velocity"}
_GEOMETRY = {
    "size": ("scale", "property factor"),
    "asset": ("replace_asset", "asset_from"),
    "initial_position": ("set", "property value"),
    "initial_rotation": ("set", "property value"),
}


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
    if a.get("parts") or b.get("parts"):
        # Compare each component, so an open assembly keeps its cavities.
        return min(_distance(aa, bb) for aa in _boxes(a) for bb in _boxes(b))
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


def _boxes(obj):
    if not obj.get("parts"):
        yield obj
        return
    for part in obj["parts"]:
        low, high = primitives.bounds([part], obj["rotation"])
        yield dict(shape=part["shape"], size=high-low,
                   position=np.asarray(obj["position"]) + (low+high)/2)


def _place_new(obj, objects):
    for key, other in objects.items():
        if obj.get("fill", {}).get("container") == key:
            # The cavity defines the clearance, including for round polygonal walls.
            continue
        clearance = _distance(obj, other)
        if clearance < -1e-5:
            raise ValueError(f"New object {obj['id']} penetrates {key} by {-clearance:g} m")
        if clearance <= 1e-5 and other["position"][2] < obj["position"][2]:
            obj["resting_on"] = key


def _new_fill(edit, objects):
    fill = edit["fill"]
    _fields(fill, "container section fraction")
    name = _id(fill["container"])
    vessel = objects.get(name)
    if (edit.get("material") not in ("liquid", "sand") or not vessel or not vessel.get("parts")
            or not vessel.get("hollow") or vessel["cavity"]["section"] != fill["section"]
            or vessel["rotation"][2][2] < .99999
            or any(o.get("fill", {}).get("container") == name for o in objects.values())):
        raise ValueError("Add liquid or sand to an empty upright vessel with a matching section")
    fraction = number(fill["fraction"], "fill fraction", 0, 1)
    size = primitives.fill_size(vessel["size"], fraction)
    geometry = dict(shape="cylinder" if fill["section"] == "round" else "box", size_m=size)
    return geometry, primitives.fill_position(vessel, size).tolist(), deepcopy(vessel["rotation"])


def _create(edit, scene, objects):
    """Create a rigid body or material volume at rest, without a donor."""
    material = edit.get("material", "rigid")
    if not isinstance(material, str) or material not in ACTIVE_FIELDS:
        raise ValueError("Expected rigid, elastic, plastic, sand or liquid")
    fields = ("mass", "friction", "restitution") if material == "rigid" else ACTIVE_FIELDS[material]
    location = "fill" if "fill" in edit else "geometry position"
    required = f"op object_id frame_index color {location} " + " ".join(fields)
    _fields(edit, required + (" material" if "material" in edit else ""))
    name = edit["object_id"]
    if edit["frame_index"] or name in objects:
        raise ValueError("New geometry requires a new ID and frame_index 0")
    if "fill" in edit:
        geometry, position, rotation = _new_fill(edit, objects)
    else:
        geometry = edit["geometry"]
        if (not isinstance(geometry, dict) or geometry.get("shape") == "plane"
                or geometry.keys() - {"shape", "size_m", "rotation_deg", "parts"}):
            raise ValueError("Expected a finite primitive geometry without extra fields")
        position = vector(edit["position"], "position (m)")
        rotation = primitives.rotation(geometry.get("rotation_deg", [0]*3))
    spec = primitives.plan_geometry(geometry, scene.get("asset_mode"))
    fixed = material == "rigid" and edit["mass"] is None
    obj = dict(id=name, shape=spec["shape"], size=spec["size_m"], resting_on=None,
               position=position, rotation=rotation, dynamic=not fixed,
               role="fixed" if fixed else "free", simulation_material=material,
               parts=primitives.body_parts(spec, primitives.rgb(edit["color"])))
    if "fill" in edit:
        obj["fill"] = deepcopy(edit["fill"])
    _place_new(obj, objects)
    props = {k: edit[k] for k in fields if not (fixed and k == "mass")}
    body = decode_body(name, dict(fixed=fixed, material=material, velocity=[0.]*3,
                                  angular_velocity=[0.]*3, **props))
    # Populate defaults exactly as for a source body.
    source = serialize_program(dict(bodies={name: body}, events=[], gravity=[0, 0, -9.81]))
    compiled = compile_program(source, dict(scene, objects=[obj]))
    return obj, compiled["bodies"][name]


def _clone(edit, objects, bodies):
    name, template = edit["object_id"], _id(edit.get("clone_from"))
    location = "midpoint" if "midpoint" in edit else "position"
    _fields(edit, f"op object_id frame_index clone_from {location}")
    if edit["frame_index"] or name in objects or template not in objects:
        raise ValueError("add requires a new ID, existing template and frame_index 0")
    if bodies[template]["fixed"] or not (objects[template].get("asset") or objects[template].get("parts")):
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
    _place_new(clone, objects)
    body = dict(deepcopy(bodies[template]), velocity=[0., 0., 0.], angular_velocity=[0., 0., 0.])
    return clone, body


def _value(edit, body, before):
    prop = edit["property"]
    scale = edit["op"] == "scale"
    _fields(edit, "op object_id frame_index property " + ("factor" if scale else "value"))
    if scale:
        factor = number(edit["factor"], "factor", 0)
    if prop in _VELOCITIES:
        if edit["frame_index"] or body["fixed"]:
            raise ValueError(f"Only dynamic bodies can change {prop} at frame_index 0")
        value = [v * factor for v in before] if scale else edit["value"]
        return vector(value, prop)
    if prop not in ACTIVE_FIELDS[body["material"]] or (
            prop == "density" and body["material"] == "rigid") or (prop == "mass" and body["fixed"]):
        raise ValueError(f"Unsupported {body['solver']} {body['material']} property {prop}")
    if scale and before is None:
        raise ValueError("Relative mass requires a measured or explicit source mass")
    value = before * factor if scale else edit["value"]
    if body["material"] == "liquid" and prop == "poisson" and value == 0:
        raise ValueError("Liquid pressure requires positive poisson")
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


def _gravity(edit, before):
    if edit.get("object_id") != "world" or edit["frame_index"] != 0:
        raise ValueError("Gravity requires world.gravity at frame_index 0")
    if edit["op"] == "scale":
        _fields(edit, "op object_id frame_index property factor")
        factor = number(edit["factor"], "gravity factor", 0)
        after = [v * factor for v in before]
    elif edit["op"] == "set":
        _fields(edit, "op object_id frame_index property value")
        after = vector(edit["value"], "gravity (m/s²)")
    else:
        raise ValueError("Use set or scale for gravity")
    if math.hypot(*after) > 100 or before == after:
        raise ValueError("Gravity must change and have magnitude at most 100 m/s²")
    return after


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
        is_gravity = edit.get("property") == "gravity"
        if not is_gravity and (name in removed or (op != "add" and name not in objects)):
            raise ValueError(f"Unknown or already removed object {name}")
        if op == "append_event":
            # An event can target a new clone or follow a frame-zero removal.
            event = _append(edit, dict(scene, objects=list(objects.values())), program)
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
        if is_gravity:
            if (name, "gravity", i) in assigned:
                raise ValueError("Conflicting gravity edits")
            before = program["gravity"]
            after = program["gravity"] = _gravity(edit, before)
            changes.append(dict(change, property="gravity", before=before, after=after))
            assigned.add((name, "gravity", i))
        elif op == "add":
            if "geometry" in edit or "fill" in edit:
                obj, body = _create(edit, scene, objects)
                key = "fill" if "fill" in edit else "geometry"
                change[key] = deepcopy(edit[key])
                change["material"] = body["material"]
            else:
                obj, body = _clone(edit, objects, bodies)
                change.update(clone_from=edit["clone_from"])
            objects[name], bodies[name] = obj, body
            changes.append(dict(change, property="presence", before=False, after=True,
                                position=list(obj["position"])))
        elif op == "remove":
            _fields(edit, "op object_id frame_index")
            if name not in sources or any(c["object_id"] == name and c["frame_index"] == i
                                          and c["property"] != "gravity" for c in changes):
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
        elif op in ("scale", "set", "replace_asset"):
            prop = "asset" if op == "replace_asset" else edit.get("property")
            if not isinstance(prop, str):
                raise ValueError("Expected property name")
            if (name, prop, i) in assigned:
                raise ValueError("Conflicting edits to the same field and frame")
            if prop in _GEOMETRY:
                expected, fields = _GEOMETRY[prop]
                if i or op != expected:
                    raise ValueError(f"{prop} requires {expected} at frame_index 0")
                if prop == "asset" and (name, "size", 0) in assigned:
                    raise ValueError("Replace asset before resizing it")
                _fields(edit, "op object_id frame_index " + fields)
                changes.append(dict(change, **edit_geometry(objects, edit, prop)))
                assigned.add((name, prop, i))
                continue
            if prop not in _VELOCITIES and prop not in MATERIAL_FIELDS:
                raise ValueError(f"Unknown property {prop!r}")
            assigned.add((name, prop, i))
            field = _VELOCITIES.get(prop, prop)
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
