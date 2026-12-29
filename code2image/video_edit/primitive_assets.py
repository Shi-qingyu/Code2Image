"""Register primitive colliders and initial material volumes from source masks.

Camera intrinsics and pitch are priors, not recovered ground truth. Estimate
depth by matching projected sizes, then enforce the visible support graph.
"""
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from ..runtime import write_json
from . import primitives
from .assets import _image, _keyframe, _visible_mask
from .cache import read


def _background(source, tracks, canvas, indices, out):
    """Keep observed background pixels and extrapolate holes from nearby colors."""
    samples = []
    for i in indices:
        with Image.open(source / f"frames/{i:05d}.png") as frame:
            rgb = frame.convert("RGB").resize(canvas, Image.Resampling.LANCZOS)
        mask = Image.new("L", canvas)
        for name, rows in tracks.items():
            if rows.get(i, {}).get("status") == "visible":
                with Image.open(source / f"masks/{name}/{i:05d}.png") as image:
                    region = image.convert("L").resize(canvas, Image.Resampling.NEAREST)
                mask.paste(255, mask=region.point(lambda p: 255 if p else 0))
        sample = np.asarray(rgb).astype(np.uint16)
        sample[np.asarray(mask.filter(ImageFilter.MaxFilter(5))) > 0] = 256
        samples.append(sample)
    stack = np.stack(samples)
    stack.sort(axis=0)
    count = (stack[..., 0] < 256).sum(axis=0)
    y, x = np.indices(count.shape)
    rgb = np.minimum(255, stack[count//2, y, x]).astype(np.uint8)
    alpha = (count > 0).astype(np.uint8) * 255
    Image.fromarray(255 - alpha).save(out / "background_mask.png")
    # Reconstruct never-visible regions with an alpha-weighted image pyramid.
    layer = Image.fromarray(np.dstack((rgb, alpha)))
    pyramid = [layer]
    while layer.getextrema()[3][0] == 0 and max(layer.size) > 1:
        layer = layer.resize(tuple(max(1, s//2) for s in layer.size), Image.Resampling.BOX)
        pyramid.append(layer)
    plate = Image.new("RGB", layer.size, (150, 153, 156))
    for layer in reversed(pyramid):
        plate = plate.resize(layer.size, Image.Resampling.BILINEAR)
        plate.paste(layer.convert("RGB"), mask=layer.getchannel("A"))
    plate.save(out / "background.png")
    return float((count == 0).mean())


def _camera(width, height, fov, pitch):
    focal = .5 * height / np.tan(np.deg2rad(fov) / 2)
    K = np.array([[focal, 0., (width-1)/2], [0., focal, (height-1)/2], [0., 0., 1.]])
    c, s = np.cos(np.deg2rad(pitch)), np.sin(np.deg2rad(pitch))
    return K, np.array([[1., 0., 0.], [0., -s, -c], [0., c, -s]])


def _anchor(obj, row, K, view):
    """Fit the projected silhouette's center and diagonal at fixed orientation."""
    lo, hi = np.asarray(row["bbox_px"], float).reshape(2, 2)
    desired = np.linalg.norm(hi - lo)
    if desired <= 0 or np.any(hi <= lo):
        raise ValueError(f"{obj['id']}: degenerate tracking box")
    vertices = np.concatenate([primitives.triangulate(p)[0] for p in obj["parts"]])
    camera = vertices @ np.asarray(obj["rotation"]).T @ view.T
    target = (lo + hi) / 2
    ray = np.linalg.solve(K, [*target, 1.])
    # Start with weak perspective, then account for varying vertex depths.
    depth = K[0, 0] * np.linalg.norm(np.ptp(camera[:, :2], axis=0)) / desired
    for _ in range(5):
        depth = max(depth, -camera[:, 2].min() + 1e-5)
        pixels = (camera + ray * depth) @ K.T
        uv = pixels[:, :2] / pixels[:, 2:]
        a, b = uv.min(0), uv.max(0)
        ray[:2] += (target - (a+b)/2) / K[0, 0]
        depth *= np.clip(np.linalg.norm(b-a) / desired, .5, 2.)
    return view.T @ ray * depth


def _register(objects, anchors, height):
    """Estimate camera height from ground contacts and seat objects bottom-up."""
    extents = {o["id"]: np.array(primitives.bounds(o["parts"], o["rotation"]))[:, 2]
               for o in objects.values() if o.get("parts")}
    if height is None:
        # A support chain ending at the plane gives a metric elevation estimate.
        level = {k: 0. for k, o in objects.items() if o["shape"] == "plane"}
        for _ in objects:
            ready = {k: level[o["resting_on"]] + np.ptp(extents[k]) for k, o in objects.items()
                     if k not in level and o.get("resting_on") in level}
            if not ready:
                break
            level.update(ready)
        estimates = [level[k] - extents[k][1] - p[2] for k, p in anchors.items() if k in level]
        valid = [h for h in estimates if h > .01]
        height = float(np.median(valid)) if valid else 1.2
    eye = np.array([0., 0., height])
    tops = {}

    def place(k):
        if k in tops:
            return tops[k]
        obj = objects[k]
        if obj["shape"] == "plane":
            tops[k] = 0.
            return 0.
        if "fill" in obj:
            vessel = objects[obj["fill"]["container"]]
            place(vessel["id"])
            p = primitives.fill_position(vessel, obj["size"])
        else:
            p = anchors[k] + eye
        parent = obj.get("resting_on")
        if parent:
            target = place(parent) - extents[k][0]
            # Preserve the image ray unless the support and size cues disagree strongly.
            if abs(anchors[k][2]) > 1.e-6:
                scale = (target-height) / anchors[k][2]
                if .6 < scale < 1.6:
                    p = eye + scale * anchors[k]
            p[2] = target
        obj["position"] = p.tolist()
        obj["depth"] = float(np.linalg.norm(p-eye))
        tops[k] = p[2] + extents[k][1]
        return tops[k]

    for name in objects:
        place(name)
    return eye


def _observation(source, obj, visual, rows, size):
    """Prefer early silhouettes for volumes. Clear fills may have no separate mask."""
    index = visual["keyframe"]
    if "fill" in obj and not any(r["status"] == "visible" for r in rows.values()):
        box = np.asarray(visual["bbox_2d"]) * np.tile(size, 2) / 1000
        x, y = np.floor(box[:2]).astype(int)
        r, b = np.ceil(box[2:]).astype(int)
        return index, np.median(_image(source, index)[y:b, x:r], axis=(0, 1)) / 255
    if (obj["simulation_material"] in ("elastic", "plastic", "sand", "liquid")
            or rows.get(index, {}).get("status") != "visible"):
        index = _keyframe(source, obj, rows.values(), size)
    mask = _visible_mask(source, obj["id"], rows[index], size)
    return index, np.median(_image(source, index)[mask], axis=0) / 255


def reconstruct(source, out, *, mode, width, fov_y=36., pitch=12., camera_height=None):
    source, out = Path(source), Path(out)
    info, inventory, plan, raw = (read(source / f"{name}.json")
                                  for name in ("frames", "inventory", "scene_plan", "tracks"))
    visual = {o["id"]: o for o in inventory["objects"]}
    objects = {o["id"]: o.copy() for o in plan["objects"]}
    if objects.keys() != visual.keys():
        raise ValueError("Inconsistent source inventory and primitive plan")
    size = (info["width"], info["height"])
    canvas = (width, width * 9 // 16)
    if size[0] * canvas[1] != size[1] * width:
        raise ValueError("Expected a 16:9 source")
    K, R = _camera(*size, fov_y, pitch)
    tracks = defaultdict(dict)
    for r in raw["tracks"]:
        tracks[r["id"]][r["frame_index"]] = r
    if sum(o["shape"] == "plane" for o in objects.values()) > 1:
        raise ValueError("Use one horizontal plane and finite boxes for other supports")
    if not any(o["shape"] == "plane" for o in objects.values()):
        name = next(f"support_{i}" for i in range(len(objects)+1) if f"support_{i}" not in objects)
        objects[name] = dict(id=name, shape="plane", dynamic=False, role="fixed",
                             resting_on=None, inferred_ground=True, material_candidates=["ground"])
    assets = out / "assets"
    assets.mkdir()
    anchors = {}
    for j, (name, obj) in enumerate(objects.items()):
        geometry = primitives.plan_geometry(obj, mode)
        obj.update(description=visual.get(name, {}).get("appearance", "ground"),
                   material=obj["material_candidates"][0],
                   simulation_material=obj.get("simulation_material", "rigid"),
                   rotation=primitives.rotation(geometry.get("rotation_deg", [0]*3)))
        obj.pop("rotation_deg", None)
        obj.pop("color", None)
        obj.pop("size_m", None)
        if obj["shape"] == "plane":
            obj.update(size=[10., 10., .01], position=[0., 0., 0.])
            continue
        rows = tracks[name]
        index, color = _observation(source, obj, visual[name], rows, size)
        obj.update(keyframe=index, size=geometry["size_m"], parts=primitives.body_parts(geometry, color))
        if "fill" in obj:
            parent = objects[obj["fill"]["container"]]
            obj["rotation"] = parent.get("rotation") or primitives.rotation(parent.get("rotation_deg", [0]*3))
        else:
            anchors[name] = _anchor(obj, rows[index], K, R)
        if obj.get("hollow"):
            parts, cavity = primitives.open_vessel(obj["shape"], obj["size"], obj["parts"][0]["color"])
            obj.update(shape="compound", parts=parts, cavity=cavity)
        primitives.write_obj(assets / f"object_{j:03d}.obj", obj["parts"])
    if not anchors:
        raise ValueError("A primitive scene needs at least one finite object")
    eye = _register(objects, anchors, camera_height)
    view = np.eye(4)
    view[:3, :3], view[:3, 3] = R, -R @ eye
    draft_K = _camera(*canvas, fov_y, pitch)[0]
    frame_count = len(info["frames"])
    coverage = _background(source, {k: tracks[k] for k, o in objects.items() if o.get("parts")}, canvas,
                           np.linspace(0, frame_count-1, min(frame_count, 9), dtype=int), out)
    camera = dict(width=width, height=canvas[1], fps=info["fps"], frames=frame_count,
                  K=draft_K.tolist(), source_K=K.tolist(), view=view.tolist(),
                  camera_position=eye.tolist(), source_size=list(size), camera_pitch=pitch,
                  fov_y=fov_y, background=str(source / "background.png"), inpaint_fraction=coverage)
    write_json(out / "camera.json", camera)
    write_json(out / "scene_assets.json", dict(camera, objects=list(objects.values()),
               constraints=plan["contact_chain"], asset_mode=mode))
