"""Optional OpenAI-compatible chat planner. Model output is data only."""

import base64
import json
import mimetypes
import os
from urllib.request import Request, urlopen

from .scene import MATERIALS, parse_scene


COMMON = """Return exactly one JSON object without commentary. SI units, +Z up, right handed,
xyzw quaternions. Use initial conditions only. Each object has a unique string id.
Allowed optional dynamics fields: material (%s), static (boolean), mass (kg),
friction >= 0, restitution in [0,1], gravity (boolean), initial_velocity [vx,vy,vz] m/s,
angular_velocity [wx,wy,wz] rad/s. Static bodies have no velocities.""" % ", ".join(MATERIALS)

SCENE = """
Generate a sparse 3D Gaussian scene for simulation. Use only objects and camera as top-level
fields. Objects also have position (world center of mass), optional rotation, and 1 to 16
gaussians in the object's LOCAL frame. Each Gaussian has position, scale (three positive
physical half extents), shape (sphere with equal radii or box), color (RGB in [0,1]),
optional rotation, opacity 0..1 and texture (solid or basketball on a sphere).
Include finite static support surfaces if needed. Avoid overlap and frame all motion.
Example:
{"camera":{"eye":[1,-4,2],"target":[0,0,1],"fov_y":35},"objects":[
{"id":"ball","position":[0,0,2],"material":"rubber","gaussians":[
{"position":[0,0,0],"shape":"sphere","scale":[0.12,0.12,0.12],"color":[1,0.4,0.1],"texture":"basketball"}]},
{"id":"table","position":[0,0,0.8],"static":true,"material":"wood","gaussians":[
{"position":[0,0,0],"shape":"box","scale":[1,0.5,0.04],"color":[0.5,0.3,0.1]}]}]}
"""

RECONSTRUCTION = """
Use the image as the initial frame. For every moving rigid body also include
"bbox_2d": [left, top, right, bottom] in the object's JSON, in image coordinates
normalized to 0..1000 per axis. Give each instance its own tight box, not a group.
Use one centered sphere for a ball or one centered box for another moving body.
Estimate its dimensions in meters. Its longest dimension calibrates the reconstruction.
Match the camera and metric object depths to the image. +X is right, +Y goes
into the scene. Use a landscape 16:9 view with the whole image centered inside.
Represent the ground, table or supports as static boxes without bbox_2d.
For objects already resting on a horizontal surface add "resting_on": "support_id"
to the resting object. Omit this field if initially airborne. Describe the requested
action using gravity, material, initial linear and angular velocities. Never attach
velocities to the supports. Do not use any fields other than those listed above.
"""

MOTION = """
Given the fixed scene below, update only dynamics. Return {"objects":[{"id":"existing_id",
"initial_velocity":[0.5,0,0]}]} with one or more patches. Do not return geometry or camera.
"""
DYNAMICS = {"id", "material", "static", "mass", "friction", "restitution",
            "gravity", "initial_velocity", "angular_velocity"}


def _patch_motion(template, result):
    patches = result.get("objects")
    if set(result) != {"objects"} or not isinstance(patches, list) or not patches:
        raise ValueError("expected a list of motion patches in objects")
    objects = {o["id"]: o.copy() for o in template["objects"]}
    seen = set()
    for patch in patches:
        if not isinstance(patch, dict) or patch.keys() - DYNAMICS:
            raise ValueError("motion patch contains non-dynamics fields")
        name = patch.get("id")
        if not isinstance(name, str) or name not in objects or name in seen:
            raise ValueError(f"unknown or repeated motion patch id {name!r}")
        seen.add(name)
        obj = objects[name]
        # Normalize shorthand before the patch so motion can be changed even
        # on templates with a "free_fall" label or a saved static (mass=0) body.
        obj.setdefault("static", obj.get("motion") == "static" or obj.get("mass") == 0)
        obj.pop("motion", None)
        if patch.get("material", obj.get("material")) != obj.get("material"):
            for key in ("mass", "friction", "restitution"):
                obj.pop(key, None)
        if patch.get("static") is False and obj.get("mass") == 0:
            obj.pop("mass")
        if patch.get("static") is True:
            obj.pop("initial_velocity", None)
            obj.pop("angular_velocity", None)
        obj.update(patch)
    return {**template, "objects": list(objects.values())}


def scene_instructions(*, sam3d=False, template=None):
    if template is not None:
        parse_scene(template)
        return COMMON + MOTION + json.dumps(template, ensure_ascii=False)
    instructions = COMMON + SCENE
    if sam3d:
        instructions += RECONSTRUCTION
    return instructions


def decode_scene(text, prompt, seed, *, sam3d=False, template=None):
    text = text.strip()
    if text.startswith("```") and text.endswith("```"):
        text = text.removeprefix("```").removeprefix("json")[:-3].strip()
    result = json.loads(text)
    if not isinstance(result, dict):
        raise ValueError("planner must return a JSON object")
    # Some VLMs use the motion language's spelling in the initial scene.
    # Keep the scene schema strict and reject conflicting declarations.
    if isinstance(result.get("objects"), list):
        for obj in result["objects"]:
            if isinstance(obj, dict) and "initial_angular_velocity" in obj:
                if "angular_velocity" in obj:
                    raise ValueError("specify angular_velocity only once")
                obj["angular_velocity"] = obj.pop("initial_angular_velocity")
    scene = result if template is None else _patch_motion(template, result)
    scene.update(prompt=prompt, seed=seed)
    if sam3d:
        from .reconstruction import split_plan
        split_plan(scene)
    else:
        parse_scene(scene)
    return scene


def complete(instructions, prompt, *, model, base_url, image=None, seed=0, timeout=120):
    """Send a multimodal request to the selected Chat Completions VLM."""
    content = prompt
    if image is not None:
        mime = mimetypes.guess_type(image.name)[0]
        if mime not in ("image/png", "image/jpeg", "image/webp"):
            raise ValueError("use a PNG, JPEG or WebP reference")
        encoded = base64.b64encode(image.read_bytes()).decode("ascii")
        content = [{"type": "text", "text": prompt},
                   {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}}]
    payload = {"model": model, "temperature": 0, "seed": seed, "messages": [
        {"role": "system", "content": instructions}, {"role": "user", "content": content}]}
    headers = {"Content-Type": "application/json"}
    if key := os.environ.get("CODE2IMAGE_API_KEY"):
        headers["Authorization"] = f"Bearer {key}"
    request = Request(base_url.rstrip("/") + "/chat/completions",
                      data=json.dumps(payload).encode(), headers=headers)
    with urlopen(request, timeout=timeout) as response:
        reply = json.load(response)
    try:
        text = reply["choices"][0]["message"]["content"]
    except (IndexError, KeyError, TypeError) as exc:
        raise ValueError("VLM did not return message.content") from exc
    if not isinstance(text, str) or not text.strip():
        raise ValueError("VLM returned empty message.content")
    return text, {"model": model, "seed": seed, "usage": reply.get("usage")}


def plan(prompt, model, base_url, *, image=None, template=None, seed=None, sam3d=False):
    if sam3d and (image is None or template is not None):
        raise ValueError("SAM 3D planning requires an image and no motion template")
    instructions = scene_instructions(sam3d=sam3d, template=template)
    if seed is None:
        seed = (template or {}).get("seed", 0)
    text, info = complete(instructions, prompt, model=model, base_url=base_url, image=image, seed=seed)
    try:
        scene = decode_scene(text, prompt, seed, sam3d=sam3d, template=template)
    except json.JSONDecodeError as exc:
        raise ValueError("planner did not return a JSON scene in message.content") from exc
    return scene, info
