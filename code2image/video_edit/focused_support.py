"""Check declared rest contacts against the registered support triangles."""

from copy import deepcopy
from functools import lru_cache
from pathlib import Path

import numpy as np


def _faces(stream):
    """Read positive OBJ indices exported by SAM 3D, including texture references."""
    for line in stream:
        line = line.lstrip()
        if line.startswith((b"f ", b"f\t")):
            fields = line.partition(b"#")[0].split()[1:]
            if len(fields) != 3:
                raise ValueError("expected triangular OBJ faces")
            yield b" ".join(part.partition(b"/")[0] for part in fields)


@lru_cache(maxsize=2)
def _mesh(path, revision):
    # Two actors often share a support, as do the accepted and edited programs.
    with path.open("rb") as stream:
        rows = (s for line in stream if (s := line.lstrip()).startswith((b"v ", b"v\t")))
        vertices = np.loadtxt(rows, usecols=(1, 2, 3), ndmin=2)
        stream.seek(0)
        faces = np.loadtxt(_faces(stream), dtype=np.int32, ndmin=2)
    if (
        not len(vertices)
        or not np.isfinite(vertices).all()
        or not len(faces)
        or faces.min() < 1
        or faces.max() > len(vertices)
    ):
        raise ValueError("invalid OBJ vertex or face")
    return vertices, faces - 1


def _surface(support, x, y):
    """Highest vertical ray intersection at each (x, y), -inf outside the mesh."""
    path = Path(support["mesh"])
    info = path.stat()
    local, faces = _mesh(path, (info.st_mtime_ns, info.st_size))
    rotation = np.asarray(support.get("rotation", np.eye(3)))
    vertices = (local * support.get("mesh_scale", 1.0)) @ rotation.T + support["position"]
    # Cull by horizontal extent before forming barycentric coordinates. This
    # bounds memory for dense SAM meshes with hundreds of thousands of faces.
    xx = vertices[:, 0][faces]
    lo, hi = xx.min(axis=1), xx.max(axis=1)
    height = np.full((len(x), len(y)), -np.inf)
    for i, px in enumerate(x):
        active = faces[(lo <= px) & (hi >= px)]
        if not len(active):
            continue
        a, b, c = vertices[active].transpose(1, 0, 2)
        u, v = b - a, c - a
        det = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
        dx, dy = px - a[:, :1], y - a[:, 1:2]
        with np.errstate(invalid="ignore", divide="ignore"):
            s = (dx * v[:, 1:2] - dy * v[:, :1]) / det[:, None]
            t = (dy * u[:, :1] - dx * u[:, 1:2]) / det[:, None]
            z = a[:, 2:] + s * u[:, 2:] + t * v[:, 2:]
        hit = (np.abs(det[:, None]) > 1e-14) & (s >= -1e-9) & (t >= -1e-9) & (s + t <= 1 + 1e-9)
        height[i] = np.where(hit, z, -np.inf).max(axis=0)
    return height


def _skip(obj, support, body, program, dependents):
    base = program["bodies"][support["id"]]
    if not base["fixed"] or support.get("dynamic"):
        return "moving support"
    if any(item.get(k) for item in (obj, support) for k in ("parts", "fill", "cavity", "hollow")):
        return "compound, filled or hollow geometry"
    if any(np.asarray(o.get("rotation", np.eye(3)))[2, 2] < 0.99999 for o in (obj, support)):
        return "tilted geometry"
    if obj["id"] in dependents:
        return "supports other bodies"
    if obj.get("role") == "driven" or any(
        e.get("target") in (obj["id"], support["id"]) for e in program.get("events", [])
    ):
        return "driven or scheduled motion"
    gx, gy, gz = program.get("gravity", (0, 0, -9.81))
    if gx or gy or gz >= 0 or abs(body.get("velocity", (0, 0, 0))[2]) > 0.01:
        return "nonvertical gravity or vertical motion"
    if body.get("material") in ("liquid", "sand"):
        return "loose material"
    if not support.get("mesh"):
        return "missing support mesh"
    return None


def _check(obj, support, body, objects):
    pos = np.array(obj["position"], dtype=float)
    size = np.asarray(obj["size"])
    bottom = pos[2] - size[2] / 2
    top = support["position"][2] + support["size"][2] / 2
    # Only consider a body already placed at rest height. Do not pull an
    # airborne body onto a surface it might reach later in the clip.
    if abs(bottom - top) > min(0.01, 0.05 * size[2]):
        return {"status": "skipped", "reason": "not at nominal rest height"}
    radius = min(0.25, 0.75 * min(size[:2]))
    step = radius / 18
    offsets = np.arange(-21, 22) * step
    height = _surface(support, pos[0] + offsets, pos[1] + offsets)
    tol = min(0.025, 0.08 * size[2])
    near = (height >= bottom - tol) & (height <= bottom + 0.001)
    if near[21, 21]:
        return {"status": "supported", "surface_z_m": float(height[21, 21])}
    # A hit below the top or an opening between opposite edges can be a
    # cavity. Do not move a body out of the cavity or onto the rim.
    if np.isfinite(height[21, 21]) or (near & near[::-1, ::-1]).any():
        return {"status": "unsupported", "reason": "ambiguous opening or lower surface"}
    # Require a locally level interior patch around the new center. A single
    # hit on a lip or the side of a reconstructed ramp is insufficient.
    windows = np.lib.stride_tricks.sliding_window_view(height, (7, 7))
    low, high = windows.min(axis=(2, 3)), windows.max(axis=(2, 3))
    x, y = np.meshgrid(offsets[3:-3], offsets[3:-3], indexing="ij")
    distance = np.hypot(x, y)
    vx, vy, _ = body.get("velocity", (0, 0, 0))
    valid = (
        (distance <= radius)
        & (low >= bottom - tol)
        & (high <= bottom + 0.001)
        & (high <= low + 0.6 * step)
        & (x * vx + y * vy >= 0)
    )
    if not valid.any():
        return {"status": "unsupported", "reason": "no safe nearby level patch"}
    i, j = np.unravel_index(np.argmin(np.where(valid, distance, np.inf)), valid.shape)
    delta = np.array([x[i, j], y[i, j], 0.0])
    # Do not route around an obstruction by choosing some more distant
    # surface. The nearest patch must not increase overlap with its neighbors.
    extent = np.abs(obj.get("rotation", np.eye(3))) @ size
    for other in objects.values():
        if other is obj or other is support or other["shape"] == "plane":
            continue
        neighbor = np.abs(other.get("rotation", np.eye(3))) @ other["size"]
        limit = (extent + neighbor) / 2
        diff = pos - other["position"]
        overlap = np.maximum(0, limit - np.abs([diff, diff + delta]))
        before, after = np.minimum(overlap, np.minimum(extent, neighbor)).prod(axis=1)
        if after > before + 1e-12:
            return {"status": "unsupported", "reason": f"blocked by {other['id']}"}
    obj["position"] = (pos + delta).tolist()
    return {
        "status": "corrected",
        "reason": "center outside support mesh",
        "before": pos.tolist(),
        "after": obj["position"],
        "delta_m": delta.tolist(),
        "surface_z_m": float(height[i + 3, j + 3]),
    }


def correct_supports(scene, program):
    """Return an independent scene and diagnostics for explicit mesh support pairs."""
    result = deepcopy(scene)
    objects = {o["id"]: o for o in result["objects"]}
    dependents = {o.get("resting_on") for o in objects.values()}
    dependents.update(o.get("fill", {}).get("container") for o in objects.values() if o.get("fill"))
    diagnostics = []
    for name, obj in objects.items():
        support = objects.get(obj.get("resting_on"))
        body = program["bodies"][name]
        if body["fixed"] or not support or support["shape"] != "mesh":
            continue
        reason = _skip(obj, support, body, program, dependents)
        if reason:
            report = {"status": "skipped", "reason": reason}
        else:
            try:
                report = _check(obj, support, body, objects)
            except (OSError, ValueError) as exc:
                report = {"status": "skipped", "reason": f"cannot inspect support: {exc}"}
            if report["status"] == "corrected" and "camera_position" in result:
                obj["depth"] = float(
                    np.linalg.norm(np.asarray(obj["position"]) - result["camera_position"])
                )
        diagnostics.append(dict(object_id=name, support_id=support["id"], **report))
    return result, diagnostics
