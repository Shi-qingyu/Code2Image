"""Optional M2 diagnostic only. Never imported by the predicted stages."""

from copy import deepcopy
from pathlib import Path

import numpy as np

from .cache import read


def _rigid(matrix):
    """Separate Blender object scale from its local-to-world rotation."""
    value = np.asarray(matrix, float)
    if (value.shape != (4, 4) or not np.isfinite(value).all()
            or not np.allclose(value[3], [0, 0, 0, 1])):
        raise ValueError("Invalid PhyCoVE pose")
    axes = value[:3, :3]
    u, scale, vt = np.linalg.svd(axes)
    result = u @ vt
    if min(scale) < 1.e-8 or np.linalg.det(result) < 0:
        raise ValueError("Reflected or degenerate object pose")
    return result, value[:3, 3], scale


def _camera(gt, scene):
    camera = gt["camera"]
    if (camera.get("projection") != "perspective"
            or camera.get("sensor_fit") not in ("AUTO", "HORIZONTAL")):
        raise ValueError("Oracle supports a fixed perspective camera with horizontal sensor fit")
    width, height = scene["width"], scene["height"]
    w, h = camera["resolution"]
    if w*height != h*width:
        raise ValueError("Oracle aspect ratio differs from the source")
    focal = width * camera["lens_mm"] / camera["sensor_width_mm"]
    K = np.array([[focal, 0., (width - 1)/2 - width*camera["shift_x"]],
                  [0., focal, (height - 1)/2 + width*camera["shift_y"]], [0., 0., 1.]])
    matrix = np.asarray(camera["matrix_world"], float)
    _rigid(matrix)
    for i, frame in enumerate(gt["frames"]):
        if (frame["frame_index"] != i+1 or abs(frame["time_sec"] - i/scene["fps"]) > 1.e-4
                or not np.allclose(frame["camera_matrix_world"], matrix)):
            raise ValueError(f"Oracle camera or frame timing changes at index {i}")
    return K, np.diag([1., -1., -1., 1.]) @ np.linalg.inv(matrix)


def write_motion(scene: dict, source_gt: Path, target_gt: Path, id_map: dict[str, str],
                 out: Path) -> dict:
    """Drive SAM assets by ground truth relative to their source keyframes.

    The caller supplies a dedicated oracle directory and an explicit tracked
    ID to GT ID map. This adapter supports rigid SET and DELETE. Adding a body
    requires an asset that does not exist in this source reconstruction.
    """
    src, dst = read(Path(source_gt)), read(Path(target_gt))
    if (src["scene"] != dst["scene"] or src["case_id"] != "source"
            or any(gt["fps"] != scene["fps"] or len(gt["frames"]) != scene["frames"]
                   or gt.get("units") != "m" for gt in (src, dst))):
        raise ValueError("Oracle requires matching metric source and target timelines")
    K, view = _camera(src, scene)
    other_K, other_view = _camera(dst, scene)
    if not np.allclose(K, other_K) or not np.allclose(view, other_view):
        raise ValueError("The oracle source and target must share a camera")
    new = deepcopy(scene)
    assets = {o["id"]: o for o in new["objects"] if o.get("asset")}
    if (set(assets) != set(id_map) or len(set(id_map.values())) != len(assets)
            or set(id_map.values()) - set(src["objects"])):
        raise ValueError("Provide a unique source GT ID for each reconstructed asset")
    added = set(dst["objects"]) - set(src["objects"])
    if added:
        raise ValueError(f"Oracle ADD requires separate assets for {sorted(added)}")
    out = Path(out).resolve()
    motion = out / "motion"
    folder = out / "assets"
    motion.mkdir(parents=True, exist_ok=True)
    folder.mkdir(parents=True, exist_ok=True)
    # Orient each asset at its reference frame in the Blender world through
    # the common camera convention. The mesh origin is its local AABB center.
    alignment = view[:3, :3].T @ np.array(scene["view"])[:3, :3]
    anchors = {}
    for j, (name, obj) in enumerate(assets.items()):
        gt_id = id_map[name]
        key = obj["keyframe"]
        reference = src["frames"][key][gt_id]
        if not reference["present"]:
            raise ValueError(f"{name}: absent at the asset keyframe")
        R, p, scale = _rigid(reference["matrix_world"])
        anchors[name] = (R.T @ alignment, p, scale)
        meta = src["objects"][gt_id]
        dimensions = np.asarray(meta.get("dimensions", []), float)
        if "radius" in meta:
            dimensions = np.full(3, 2. * meta["radius"])
        if dimensions.shape != (3,) or not np.all(np.isfinite(dimensions) & (dimensions > 0)):
            raise ValueError(f"{gt_id}: metric dimensions required to calibrate the asset")
        ratio = float(dimensions.max() / max(obj["size"]))
        output = folder / f"oracle_{j:03d}.npz"
        if output == Path(obj["asset"]).resolve():
            raise ValueError("Oracle output cannot replace the source asset")
        with np.load(obj["asset"], allow_pickle=False) as data:
            np.savez(output, means=data["means"] * ratio, covariances=data["covariances"] * ratio**2,
                     colors=data["colors"], opacities=data["opacities"])
        obj.update(dynamic=True, size=(np.array(obj["size"]) * ratio).tolist(),
                   asset=str(output), oracle_scale=ratio)
    for i, frame in enumerate(dst["frames"]):
        data = {}
        for name, obj in assets.items():
            gt_id = id_map[name]
            state = frame[gt_id] if gt_id in dst["objects"] else {"present": False}
            offset, center, anchor_scale = anchors[name]
            rot = alignment
            if state["present"]:
                R, center, scale = _rigid(state["matrix_world"])
                if not np.allclose(anchor_scale, scale, atol=1.e-4):
                    raise ValueError(f"{name}: varying object scale is unsupported")
                rot = R @ offset
            data[name + "__pos"] = center
            data[name + "__rot"] = rot
            data[name + "__present"] = bool(state["present"])
            if i == 0:
                obj.update(position=center.tolist(), rotation=rot.tolist())
        np.savez(motion / f"{i:05d}.npz", **data)
    new.update(K=K.tolist(), view=view.tolist(), camera_position=np.linalg.inv(view)[:3, 3].tolist(),
               oracle=dict(source=src["case_id"], target=dst["case_id"], id_map=id_map))
    return new
