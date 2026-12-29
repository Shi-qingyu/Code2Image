"""Frame-zero geometry edits shared by the solver and the draft renderer."""

from copy import deepcopy

import numpy as np

from ..genesis_program import number, vector
from .primitives import bounds


ASSET_EDIT_GUIDE = """
Additional supported edits at frame_index 0 only:
- set initial_position to a world-space [x,y,z] centre in metres or set
  initial_rotation to a right-handed orthonormal 3x3 local-to-world matrix.
- set initial_angular_velocity to a world [x,y,z] in rad/s or scale it by
  a factor. Like initial_velocity, only dynamic bodies can spin.
- Only for explicit global gravity changes use object_id "world", property
  "gravity", allowed field "world.gravity". Set a world [x,y,z] acceleration
  in m/s² or scale it by a nonnegative factor. Maximum magnitude 100 m/s².
- {"op":"scale","object_id":"item","property":"size","factor":1.5,"frame_index":0}
  uniformly scales the collision geometry and rendered asset together.
- {"op":"replace_asset","object_id":"item","asset_from":"other","frame_index":0}
  copies an existing object's visual asset, shape and dimensions. Use item.asset
  in allowed_fields. Keep the target ID, motion and physics unless explicitly
  changed by another operation. Apply replacement before any size adjustment.
Geometry changes require independent reconstructed assets, not planes or
container/fill pairs. Resizing, replacement and rotation preserve the bottom
height for supported objects unless initial_position is set explicitly.
Use known IDs except for newly added objects. Never supply asset files, paths, URLs or meshes.
"""


def rotation_matrix(value):
    """Validate JSON before passing a local-to-world rotation to either worker."""
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError("Expected a 3x3 rotation matrix")
    result = [vector(row, "rotation row") for row in value]
    R = np.asarray(result)
    if not np.allclose(R.T @ R, np.eye(3), atol=1e-4) or np.linalg.det(R) < 0:
        raise ValueError("Expected a right-handed orthonormal rotation matrix")
    return result


def _independent(obj):
    coupled = obj.get("fill") or obj.get("cavity") or obj.get("hollow")
    if obj.get("parts") and not coupled:
        return
    if (not obj.get("asset") or obj["shape"] not in ("sphere", "box", "mesh")
            or (obj["shape"] == "mesh" and not obj.get("mesh"))
            or coupled):
        raise ValueError(f"{obj['id']}: expected a reconstructed asset without a container/fill coupling")


def _half_height(obj):
    if obj.get("parts"):
        return float(-bounds(obj["parts"], obj["rotation"])[0][2])
    if obj["shape"] == "sphere":
        return obj["size"][0] / 2
    # For meshes use the registered local bounding box, just as in the MPM domain.
    z = obj.get("rotation", np.eye(3))[2]
    return float(np.abs(z) @ obj["size"]) / 2


def edit_geometry(objects, edit, prop):
    """Mutate the private patch copy only. The returned diff never includes asset paths."""
    obj = objects[edit["object_id"]]
    _independent(obj)
    height = _half_height(obj)
    if prop == "initial_position":
        before = obj["position"]
        after = obj["position"] = vector(edit["value"], "initial_position (m)")
        # The old support relationship was inferred at the source pose.
        obj["resting_on"] = None
    elif prop == "initial_rotation":
        before = obj.get("rotation", np.eye(3).tolist())
        after = obj["rotation"] = rotation_matrix(edit["value"])
    elif prop == "size":
        factor = number(edit["factor"], "size factor", 0)
        before = obj["size"]
        after = obj["size"] = vector([v * factor for v in before], "size (m)", 1e-6)
        # The renderer scales both Gaussian means and covariances. Primitive
        # colliders use size directly, OBJ colliders need their own local scale.
        if obj.get("parts"):
            for part in obj["parts"]:
                for key in ("size", "offset"):
                    part[key] = [v * factor for v in part[key]]
        else:
            obj["asset_scale"] = [v * factor for v in obj.get("asset_scale", [1.] * 3)]
        if obj["shape"] == "mesh":
            obj["mesh_scale"] = obj.get("mesh_scale", 1.) * factor
    elif prop == "asset":
        before, after = obj["id"], edit["asset_from"]
        if not isinstance(after, str) or after not in objects or before == after:
            raise ValueError("asset_from must be a distinct existing object ID")
        donor = objects[after]
        _independent(donor)
        geometry = ("asset", "asset_scale", "mesh", "mesh_scale", "shape", "size", "parts")
        if all(obj.get(field) == donor.get(field) for field in geometry):
            raise ValueError("Replacement would keep the same asset and geometry")
        for field in (*geometry, "ply", "glb", "reconstruction", "description"):
            if field in donor:
                obj[field] = deepcopy(donor[field])
            else:
                obj.pop(field, None)
    else:
        raise ValueError(f"Unsupported geometry property {prop!r}")
    if before == after:
        raise ValueError(f"No change to {obj['id']}.{prop}")
    change = dict(property=prop, before=before, after=after)
    shift = _half_height(obj) - height
    if obj.get("resting_on") and shift:
        obj["position"][2] += shift
        change["position"] = list(obj["position"])
    return change
