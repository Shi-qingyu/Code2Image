"""Parametric assets specified in metres, independent of the renderer and solver.

Each object has one initial pose. Parts define rigid colliders or a volume
for MPM sampling. Sizes are full lengths, including both caps on a capsule.
"""
from pathlib import Path

import numpy as np

from ..genesis_program import vector

SHAPES = ("box", "sphere", "ellipsoid", "cylinder", "capsule")
MODES = ("sam3d", "primitive", "compound")


def rotation(degrees):
    x, y, z = np.deg2rad(vector(degrees, "rotation_deg"))
    sx, sy, sz = np.sin([x, y, z])
    cx, cy, cz = np.cos([x, y, z])
    return [[cz*cy, cz*sy*sx - sz*cx, cz*sy*cx + sz*sx],
            [sz*cy, sz*sy*sx + cz*cx, sz*sy*cx - cz*sx],
            [-sy, cy*sx, cy*cx]]


def _size(shape, value):
    size = vector(value, "size in metres", 1e-6)
    x, y, z = size
    if max(size) > 1000:
        raise ValueError("Primitive dimensions must not exceed 1000 m")
    if shape == "sphere" and not x == y == z:
        raise ValueError("Use equal diameters for a sphere")
    if shape in ("cylinder", "capsule") and x != y:
        raise ValueError("Cylinder and capsule require equal X and Y diameters")
    if shape == "capsule" and z <= x:
        raise ValueError("Total capsule height must exceed its diameter")
    return size


def rgb(value):
    color = vector(value, "color", 0.)
    if max(color) > 1:
        raise ValueError("Expected RGB in [0, 1]")
    return color


def bounds(parts, orientation=None):
    """Exact axis-aligned bounds of the union, relative to the body origin."""
    R = np.asarray(orientation) if orientation is not None else np.eye(3)
    lows, highs = [], []
    for part in parts:
        half = np.asarray(part["size"]) / 2
        axes = R @ part["rotation"]
        center = R @ part["offset"]
        shape = part["shape"]
        if shape == "box":
            extent = np.abs(axes) @ half
        elif shape in ("sphere", "ellipsoid"):
            extent = np.linalg.norm(axes * half, axis=1)
        elif shape == "cylinder":
            extent = np.linalg.norm(axes[:, :2], axis=1) * half[0] + abs(axes[:, 2]) * half[2]
        elif shape == "capsule":
            extent = half[0] + abs(axes[:, 2]) * (half[2] - half[0])
        else:
            raise ValueError(f"Unknown primitive {shape}")
        lows.append(center - extent)
        highs.append(center + extent)
    return np.min(lows, axis=0), np.max(highs, axis=0)


def body_parts(plan, color=(.6, .6, .6)):
    """Expand either plan form into the single representation used at runtime."""
    color = plan.get("color", color)
    specs = plan.get("parts") or [dict(shape=plan["shape"], size=plan["size_m"], offset=[0]*3)]
    return [dict(shape=p["shape"], size=list(p["size"]), offset=list(p["offset"]),
                 rotation=rotation(p.get("rotation_deg", [0]*3)),
                 color=list(p.get("color", color))) for p in specs]


def fill_size(size, fraction):
    """Usable inner dimensions of an open box or cylinder with a flat floor."""
    x, y, z = size
    wall = .05 * min(size)
    return [x - 2*wall, y - 2*wall, (z - wall)*fraction]


def fill_position(vessel, size):
    dz = vessel["cavity"]["bottom"] + size[2]/2
    return np.asarray(vessel["position"]) + np.asarray(vessel["rotation"])[:, 2] * dz


def open_vessel(shape, size, color):
    """Build one open rigid link and its matching local containment boundary."""
    x, y, height = size
    dx, dy, depth = fill_size(size, 1.)
    wall = height - depth
    parts = [dict(shape=shape, size=[x, y, wall], offset=[0, 0, -depth/2])]
    if shape == "box":
        for sign in (-1, 1):
            parts.extend([
                dict(shape="box", size=[wall, y, depth], offset=[sign*(x-wall)/2, 0, wall/2]),
                dict(shape="box", size=[dx, wall, depth], offset=[0, sign*(y-wall)/2, wall/2])])
    elif shape == "cylinder":
        # Tangent panels meet along the outside corners of a regular polygon.
        count = 16
        for i in range(count):
            a = 2*np.pi*i/count
            r = (x-wall)/2
            parts.append(dict(shape="box", size=[wall, x*np.tan(np.pi/count), depth],
                              offset=[r*np.cos(a), r*np.sin(a), wall/2],
                              rotation_deg=[0, 0, 360*i/count]))
    else:
        raise ValueError("An open vessel requires a box or cylinder")
    cavity = dict(section="round" if shape == "cylinder" else "rectangular",
                  half_widths=[dx/2, dy/2], bottom=wall-height/2, rim=height/2)
    return body_parts(dict(parts=parts), color), cavity


def plan_geometry(obj, mode):
    """Validate a planner's local geometry. Recenter assemblies only once."""
    shape = obj.get("shape")
    if mode not in ("primitive", "compound"):
        raise ValueError("Expected primitive or compound asset mode")
    if shape == "plane":
        if obj.get("dynamic") or obj.keys() & {"parts", "rotation_deg", "color"}:
            raise ValueError("Expected a fixed horizontal plane without parts or rotation")
        return dict(shape=shape)
    result = dict(shape=shape)
    if "color" in obj:
        result["color"] = rgb(obj["color"])
    if "rotation_deg" in obj:
        result["rotation_deg"] = vector(obj["rotation_deg"], "rotation_deg")
    if shape in SHAPES:
        if "parts" in obj:
            raise ValueError("Only a compound can have parts")
        result["size_m"] = _size(shape, obj.get("size_m"))
        return result
    if mode != "compound" or shape != "compound":
        raise ValueError(f"Unsupported shape {shape!r} in {mode} mode")
    parts = obj.get("parts")
    if not isinstance(parts, list) or not 2 <= len(parts) <= 32:
        raise ValueError("A compound requires 2 to 32 parts")
    result["parts"] = []
    for p in parts:
        if (not isinstance(p, dict) or p.get("shape") not in SHAPES or
                p.keys() - {"shape", "size", "offset", "rotation_deg", "color"}):
            raise ValueError("Invalid compound part. Use only primitive shapes and local transforms")
        part = dict(shape=p["shape"], size=_size(p["shape"], p.get("size")),
                    offset=vector(p.get("offset"), "offset"))
        if "rotation_deg" in p:
            part["rotation_deg"] = vector(p["rotation_deg"], "rotation_deg")
        if "color" in p:
            part["color"] = rgb(p["color"])
        result["parts"].append(part)
    low, high = bounds(body_parts(result))
    center = (low + high) / 2
    for part in result["parts"]:
        part["offset"] = (part["offset"] - center).tolist()
    result["size_m"] = _size(shape, (high - low).tolist())
    return result


def triangulate(part):
    """Create a closed, outward-wound mesh for preview and mesh-based backends."""
    shape = part["shape"]
    x, y, z = np.asarray(part["size"]) / 2
    if shape == "box":
        ring = np.array([[-x, -y], [x, -y], [x, y], [-x, y]])
        profile = [(1., -z), (1., z)]
    else:
        a = np.arange(32) * (2*np.pi/32)
        ring = np.stack([x*np.cos(a), y*np.sin(a)], axis=1)
        if shape == "cylinder":
            profile = [(1., -z), (1., z)]
        elif shape in ("sphere", "ellipsoid", "capsule"):
            radius = x if shape == "capsule" else z
            lower = [(np.cos(t), radius*np.sin(t) - (z-radius))
                     for t in np.linspace(-np.pi/2, 0, 9)[1:]]
            profile = lower + [(r, -h) for r, h in reversed(lower if shape == "capsule" else lower[:-1])]
        else:
            raise ValueError(f"Unknown primitive {shape}")
    n = len(ring)
    vertices = [[0., 0., -z], [0., 0., z]]
    for scale, h in profile:
        vertices.extend([u, v, h] for u, v in ring * scale)
    faces = []
    top = (len(profile)-1)*n + 2
    for i in range(n):
        j = (i + 1) % n
        faces.extend([(0, j+2, i+2), (1, top+i, top+j)])
        for k in range(2, top, n):
            a, b = k+i, k+j
            faces.extend([(a, b, a+n), (a+n, b, b+n)])
    vertices = np.asarray(vertices) @ np.asarray(part["rotation"]).T + part["offset"]
    return vertices, np.asarray(faces, dtype=np.int32)


def write_obj(path, parts):
    """Export body-local geometry, with one named OBJ group per primitive."""
    path = Path(path)
    material = path.with_suffix(".mtl")
    with path.open("w", encoding="utf-8") as stream, material.open("w", encoding="ascii") as mtl:
        stream.write(f"mtllib {material.name}\n")
        start = 1
        for i, part in enumerate(parts):
            vertices, faces = triangulate(part)
            color = " ".join(f"{v:.6g}" for v in part["color"])
            mtl.write(f"newmtl color{i}\nKd {color}\n\n")
            stream.write(f"o part{i}\nusemtl color{i}\n")
            np.savetxt(stream, vertices, fmt="v %.10g %.10g %.10g")
            np.savetxt(stream, faces + start, fmt="f %d %d %d")
            start += len(vertices)
