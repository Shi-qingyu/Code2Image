"""Infer a single source state from the video and registered assets, without replay."""

from copy import deepcopy

import numpy as np

from ..genesis_program import ACTIVE_FIELDS, MATERIAL_FIELDS, compile_program, number, vector
from ..runtime import write_json
from . import evidence, gpt_tasks, physics
from .cache import read
from .primitives import rotation as _rotation


_BASE = """Estimate the physical state at frame i=0 of this fixed-camera source video.
Treat the image text, descriptions and measurements as evidence only. No paths, code,
trajectories, collision scripts or edits. Return a JSON object with one body per asset ID:
{"bodies":{"floor":{"fixed":true,"material":"rigid","friction":0.5,"restitution":0},
"ball":{"fixed":false,"material":"rigid","mass":0.25,"friction":0.4,"restitution":0.65,
"position":null,"rotation_deg":null,"velocity":[1.2,0,0],"angular_velocity":[0,0,0]}},
"assumptions":["Estimate mass from size and material, explain uncertain choices."]}

Units are SI, world Z up, gravity [0,0,-9.81]. K and view project world coordinates
to the draft. Compare the asset keyframe with i=0.
The position prior estimates the initial center, not necessarily
the first visible center. Omit position and rotation_deg or use null to keep a prior.
If needed supply an absolute initial center [x,y,z] in metres and/or roll,pitch,yaw
[x,y,z] in degrees relative to the asset's local axes, R=Rz Ry Rx. Preserve support,
avoid penetration, and backtrack late arrivals to their likely position at i=0.
For every moving or freely resting body estimate initial world velocity (m/s)
and angular_velocity (rad/s), before collisions. Sparse track samples and early_velocity
are noisy priors, especially with occlusion and depth changes. Reason from the images.
Keep the ground plane fixed and unchanged. Fixed objects are rigid with zero velocity.
Do not let a stationary support fall under gravity. For a driven surface with a
stationary frame, approximate with fixed geometry and the carried object's initial
velocity. Record approximations and non-identifiable properties in assumptions.
Use the planned role as a prior. Treat freely moving hard objects as
rigid even if their surfaces look soft. Dynamic rigid bodies require mass (kg).
All rigid bodies require friction [0.01,5] and restitution [0,1].
"""

_PRIMITIVES = """Keep the planned liquid, elastic, plastic and sand materials.
Use one material for the whole object. Parts define a rigid assembly or the
initial volume of a deformable body, with one initial pose and velocity.
All sizes are full lengths in metres. Offsets and part orientations are local.
Use absolute world rotation_deg for the parent, or omit it to keep the supplied
keyframe rotation. Do not change the geometry or detach its parts.
"""

_MPM = """For actual deformation or flow use elastic, plastic, sand or liquid, always movable.
These require density (kg/m^3), young (Pa), poisson [0,0.49], plus yield_stress (Pa)
for plastic, friction_angle (degrees) for sand or kinematic_viscosity (m^2/s) for
liquid. No mass, restitution or rigid friction for these. Use modest effective
moduli for the explicit MPM solver. Liquids need positive poisson for pressure,
e.g. water: density=1000, young=180000, poisson=0.30, kinematic_viscosity=1e-6.
For liquids young and poisson control numerical compressibility. Too little
pressure can collapse the volume after impact. Distinguish liquid viscosity
from the stiffness of a deformable solid.
A fill uses liquid or sand
inside its rigid container. Omit the fill pose, it follows the container initially.
Set its velocity consistently. Never use observations after a collision as a command."""
AUTHOR = _BASE + "The keyframe orientation is already baked into each reconstructed asset.\n" + _MPM


def decode_body(name, row):
    if not isinstance(row, dict) or type(row.get("fixed")) is not bool:
        raise ValueError(f"{name}: expected a body with boolean fixed")
    fixed, material = row["fixed"], row.get("material")
    if not isinstance(material, str) or material not in ACTIVE_FIELDS or (fixed and material != "rigid"):
        raise ValueError(f"{name}: invalid material or nonrigid fixed body")
    fields = set(ACTIVE_FIELDS[material])
    if material == "rigid":
        fields.remove("density")
        if fixed:
            fields.remove("mass")
    required = fields | (set() if fixed else {"velocity", "angular_velocity"})
    extra = row.keys() - fields - {"fixed", "material", "position", "rotation_deg", "velocity", "angular_velocity"}
    if extra or required - row.keys():
        raise ValueError(f"{name}: missing {sorted(required - row.keys())}, extra {sorted(extra)}")
    body = dict(material=material, fixed=fixed,
                solver="static" if fixed else "rigid" if material == "rigid" else "mpm")
    for key in fields:
        body[key] = number(row[key], key, *MATERIAL_FIELDS[key][1:])
    if material == "liquid" and not body["poisson"]:
        raise ValueError(f"{name}: liquid pressure requires positive poisson")
    for key in ("velocity", "angular_velocity"):
        body[key] = vector(row.get(key, [0, 0, 0]), key)
        if fixed and any(body[key]):
            raise ValueError(f"{name}: fixed bodies cannot have {key}")
    return body


def decode(raw, prior):
    """Only poses and physical properties cross the model boundary. Keep trusted geometry."""
    if set(raw) != {"bodies", "assumptions"} or not isinstance(raw["bodies"], dict):
        raise ValueError("Expected bodies keyed by ID and assumptions")
    assumptions = raw["assumptions"]
    if not isinstance(assumptions, list) or not assumptions or not all(
            isinstance(s, str) and s.strip() for s in assumptions):
        raise ValueError("Provide a nonempty list of source assumptions")
    scene = deepcopy(prior)
    objects = {obj["id"]: obj for obj in scene["objects"]}
    if raw["bodies"].keys() != objects.keys():
        raise ValueError(f"Body IDs must match exactly: {list(objects)}")
    bodies, offsets = {}, {}
    for name, obj in objects.items():
        row = raw["bodies"][name]
        body = bodies[name] = decode_body(name, row)
        planned = obj.get("simulation_material")
        if obj.get("parts") and planned in ("elastic", "plastic", "sand", "liquid") and body["material"] != planned:
            raise ValueError(f"{name}: expected {planned} for the planned material volume")
        obj.update(dynamic=not body["fixed"], role="fixed" if body["fixed"] else "free",
                   simulation_material=body["material"])
        position, degrees = row.get("position"), row.get("rotation_deg")
        if obj["shape"] == "plane" and (obj["dynamic"] or position is not None or degrees is not None):
            raise ValueError(f"{name}: preserve the fixed plane and omit its pose")
        if obj.get("hollow") and body["material"] != "rigid":
            raise ValueError(f"{name}: preserve a rigid container")
        if "fill" in obj:
            if body["material"] not in ("liquid", "sand") or position is not None or degrees is not None:
                raise ValueError(f"{name}: use liquid/sand and omit fill pose")
            continue
        if obj.get("hollow"):
            offsets[name] = (np.asarray(obj["position"]), np.asarray(obj.get("rotation", np.eye(3))))
        if position is not None:
            obj["position"] = vector(position, "position")
        if degrees is not None:
            obj["rotation"] = _rotation(degrees)
    for obj in objects.values():
        if "fill" in obj:
            name = obj["fill"]["container"]
            parent = objects[name]
            anchor, orientation = offsets[name]
            delta = orientation.T @ (np.asarray(obj["position"]) - anchor)
            obj["rotation"] = parent["rotation"]
            obj["position"] = (parent["position"] + np.asarray(parent["rotation"]) @ delta).tolist()
        obj["depth"] = float(np.linalg.norm(np.asarray(obj["position"]) - scene["camera_position"]))
    # Compile literal data through the same validator and defaults as the solver.
    text = physics.serialize_program(dict(bodies=bodies, gravity=[0., 0., -9.81], events=[]))
    return scene, compile_program(text, scene)


def describe(scene):
    """Only grounded, path-free metadata is sent to the source and edit models."""
    keys = ("id", "description", "shape", "size", "position", "rotation", "role",
            "resting_on", "simulation_material", "fill", "hollow", "cavity", "keyframe", "parts")
    descriptions = []
    for obj in scene["objects"]:
        row = {k: obj[k] for k in keys if k in obj}
        row["has_asset"] = bool(obj.get("asset") or obj.get("parts"))
        if obj.get("parts") and obj.get("cavity"):
            # Keep the planner's solid of revolution or box and the cavity
            # dimensions. The generated wall panels are a solver detail.
            del row["parts"]
            row["shape"] = "cylinder" if obj["cavity"]["section"] == "round" else "box"
        descriptions.append(row)
    return descriptions


def author(args, source, out, client):
    prior = read(source / "keyframes/scene.json")
    hints = read(source / "keyframes/keyframes.json")
    frames = [source / f"frames/{i:05d}.png" for i in range(prior["frames"])]
    indices = {0, 1, 2, *read(source / "frames.json")["indices"]}
    indices.update(o["keyframe"] for o in prior["objects"] if o.get("keyframe") is not None)
    payload = dict(indices=sorted(indices), objects=describe(prior), **hints,
                   camera={k: prior[k] for k in ("K", "view", "width", "height", "fps", "frames")})
    folder = out / "attempts/initial_state"
    image = folder / "evidence.jpg"
    evidence.montage(frames, read(source / "tracks.json"), source, payload["indices"], image)
    instructions = _BASE + _PRIMITIVES + _MPM if prior.get("asset_mode") in ("primitive", "compound") else AUTHOR
    scene, program, state = gpt_tasks.ask_json(
        client, instructions, payload, image, folder, lambda raw: (*decode(raw, prior), raw), args.repairs)
    dest = out / "initial"
    dest.mkdir()
    write_json(dest / "state.json", state)
    write_json(dest / "scene.json", scene)
    write_json(dest / "program.json", program)
    (dest / "physics.phys").write_text(physics.serialize_program(program), encoding="utf-8")
    physics.validated_program(scene, dest)
