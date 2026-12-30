"""Interpret quantitative instructions for the curated PhyCoVE replay inventory."""

import re

import numpy as np

from .causal import downstream, infer_contacts
from .observations import placement


def _operation(text):
    if text.startswith(("remove ", "simultaneously remove ", "drain ")):
        return "remove", 0
    if text.startswith(("add ", "place ")) or "queued behind" in text:
        return "add", 1
    if text.startswith("leave the wind"):
        return "wind", 0
    if "impact and splashing become stronger" in text:
        return "flow", 1.5
    if text.endswith("to zero."):
        factor = 0.
    elif match := re.search(r" to ([-+.0-9e]+) times its original value\.$", text):
        factor = float(match[1])
    else:
        match = re.search(r" from ([-+.0-9e]+)(?: [^ ]+)? to ([-+.0-9e]+)(?: [^ ]+)?\.$", text)
        if not match:
            raise ValueError(f"Missing edit parameter in {text}")
        before, after = float(match[1]), float(match[2])
        if "aim" in text or "contact offset" in text:
            return ("aim_up" if "height" in text else "aim_side"), after - before
        if before == 0:
            return "launch", after
        factor = after / before
    for family, words in (
        ("gravity", ("gravit",)), ("height", ("bump height", "step height")),
        ("release", ("initial release",)), ("wind", ("wind field",)),
        ("stiffness", ("modulus", "stiffness")), ("drag", ("friction", "damping", "resistance", "drag")),
        ("viscosity", ("viscosity",)), ("restitution", ("restitution",)),
        ("mass", ("mass",)), ("density", ("density",)), ("spin", ("spin",)),
        ("flow", ("flow", "pour rate")), ("speed", ("velocity", "speed", "torque")),
    ):
        if any(w in text for w in words):
            return family, factor
    raise ValueError(f"Unsupported instruction {text}")


def plan(case, specs, bindings, motion, provenance, video):
    start, text = re.fullmatch(r"From frame (\d+) onwards, (.+)", case.instruction).groups()
    start = int(start) - 1
    if not 0 <= start < video["num_frames"]:
        raise ValueError(f"Invalid edit frame {start}")
    op, factor = _operation(text.lower())
    names = bindings[case.case_id.removeprefix("edit_")].split()
    keys = [s.removeprefix("+") for s in names]
    edit = dict(operation=op, factor=factor, start=start, keys=keys, scene=case.scene, instruction=text.lower())
    source = dict(motion)
    if op == "add":
        edit["placements"] = {name[1:]: placement(specs[name[1:]]) for name in names if name.startswith("+")}
        if not edit["placements"]:
            raise ValueError("Missing insertion geometry")
        for k in edit["placements"]:
            source[k] = np.full((video["num_frames"], 4), np.nan, np.float32)
    removed = keys if op == "remove" else keys[:1] if op == "flow" and factor == 0 else []
    if set(keys) - source.keys():
        raise ValueError(f"Unbound motion keys {set(keys)-source.keys()}")
    # These source interactions have visible consequences after insertion/removal.
    reactions = {
        "orange_ball_cup_water": ["ball"], "orange_ball_ramp_collision": ["ball"],
        "apple_drop_cot_package": ["apple"], "bottle_notebook_cushion": ["bottle"],
        "orange_ball_book_bounce": ["ball"], "capybara_plush_drop": ["small"],
        "plush_chair_cushion_drop": ["toy"], "basketball_trash_bin_drop": ["basketball"],
        "orange_ball_ramp_sponge": ["ball"], "pingpong_paddle_tissue_packet": ["ball"],
        "sink_bottle_water_removal": ["bottle"], "sink_bottle_water_pair": ["bottle"],
    }
    events = infer_contacts(source, video.get("fps", 24))
    edit["downstream"] = downstream(events, keys, start)
    editable = set(keys).union(edit["downstream"])
    if op in ("remove", "add"):
        editable.update(reactions.get(case.scene, ()))
    objects = []
    for k in sorted(source, key=lambda k: -specs[k][0] * specs[k][1]):
        obj = dict(id=k, key=k, category=k, representation="bbox", editable=k in editable)
        if k in removed:
            obj["remove_from"] = start
        objects.append(obj)
    return source, dict(video=video, objects=objects, edit=edit, observations=provenance,
                        contact_events=events)
