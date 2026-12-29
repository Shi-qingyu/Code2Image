"""M2. Fixed-camera SAM 3D registration from anonymous source observations.

Run in the SAM 3D environment. The loader and the per-instance Gaussian/mesh
conversion are shared with the single-image Genesis pipeline. No edit or
benchmark metadata is read here.
"""

from collections import defaultdict
from dataclasses import replace
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from ..runtime import write_json
from ..sam3d_backend import _array, _mask, load_model
from .cache import read


def _image(source, index):
    with Image.open(source / "frames" / f"{index:05d}.png") as image:
        return np.array(image.convert("RGB"))


def _visible_mask(source, name, row, size):
    index = row["frame_index"]
    path = f"masks/{name}/{index:05d}.png"
    if row["id"] != name or row["mask_path"] != path:
        raise ValueError("Mask does not match the tracked object and frame")
    return _mask(source / path, size)


def _keyframe(source, obj, candidates, size):
    """Score clean silhouettes first, then use edge detail to avoid motion blur."""
    visible = [r for r in candidates if r["status"] == "visible"]
    if not visible:
        raise ValueError(f"{obj['id']}: no visible mask for SAM 3D")
    if obj.get("simulation_material") in ("elastic", "plastic", "sand", "liquid"):
        # A later view may already have yielded or dispersed. Bind the initial volume.
        first = min(r["frame_index"] for r in visible)
        visible = [r for r in visible if r["frame_index"] <= first + 3]
    boxes = np.array([v["bbox_px"] for v in visible])
    dims = boxes[:, 2:] - boxes[:, :2]
    areas = dims.prod(axis=1)
    typical = max(1., np.percentile(areas, 75))
    scores = []
    for r, box, wh, a in zip(visible, boxes, dims, areas):
        # Penalize a suddenly merged mask as well as a small fragment.
        score = r["confidence"] * min(a / typical, typical / a) ** .35
        if np.any(box[:2] < 2) or np.any(box[2:] >= np.array(size) - 1):
            score *= .35
        if obj["shape"] == "sphere":
            score *= wh.min() / wh.max()
        scores.append(score)
    # Evaluate a bounded number of full-resolution crops, including early
    # frames when an object may still be upright on its initial support.
    ranked = np.argsort(-np.array(scores), kind="stable")
    choices = []
    for j in ranked[:10]:
        row = visible[j]
        x, y, r, b = row["bbox_px"]
        mask = _visible_mask(source, obj["id"], row, size)[y:b, x:r]
        i = row["frame_index"]
        patch = _image(source, i)[y:b, x:r].astype(float).mean(-1)
        edges = np.abs(np.diff(patch, axis=1))[mask[:, :-1] & mask[:, 1:]]
        detail = min(1., float(edges.mean()) / 12) if len(edges) else 0.
        score = scores[j] * (.8 + .2 * mask.mean()) * (.9 + .1 * detail)
        choices.append((score, -i))
    return -max(choices)[1]


def _plate(source, tracks, size, indices, canvas, out):
    """Median of observed background pixels. Only inpaint never-revealed areas."""
    import cv2

    radius = max(2, round(canvas[1] * .012))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1,) * 2)
    # A weakly tracked object can otherwise leak into the plate on frames
    # with unknown status. Exclude its known path in those frames only.
    uncertain = {}
    for name, rows in tracks.items():
        if any(rows[i]["status"] == "unknown" for i in indices):
            path = np.zeros(size[::-1], bool)
            for row in rows.values():
                if row["status"] == "visible":
                    path |= _visible_mask(source, name, row, size)
            uncertain[name] = path
    samples = []
    for i in indices:
        occluders = np.zeros(size[::-1], bool)
        for name, rows in tracks.items():
            if rows[i]["status"] == "visible":
                occluders |= _visible_mask(source, name, rows[i], size)
            elif rows[i]["status"] == "unknown":
                occluders |= uncertain[name]
        mask = cv2.resize(occluders.astype(np.uint8), canvas, interpolation=cv2.INTER_NEAREST)
        rgb = cv2.resize(_image(source, i), canvas, interpolation=cv2.INTER_AREA)
        colors = rgb.astype(np.uint16)
        colors[cv2.dilate(mask, kernel) != 0] = 256
        samples.append(colors)
    # Sort in small strips to avoid retaining a full floating-point video.
    plate = np.empty((*canvas[::-1], 3), np.uint8)
    holes = np.empty(canvas[::-1], np.uint8)
    for y in range(0, canvas[1], 64):
        band = np.stack([p[y:y+64] for p in samples])
        band.sort(axis=0)
        valid = (band[..., 0] < 256).sum(axis=0)
        holes[y:y+64] = valid == 0
        yy, xx = np.indices(valid.shape)
        plate[y:y+64] = np.minimum(255, band[valid // 2, yy, xx])
    if holes.all():
        raise ValueError("No visible background in the sampled source frames")
    plate = cv2.inpaint(plate, holes, radius, cv2.INPAINT_TELEA)
    Image.fromarray(plate).save(out / "background.png")
    Image.fromarray(holes * 255).save(out / "background_mask.png")
    return float(holes.mean())


def _ground(points):
    """Robustly estimate upward normal and camera height in MoGe units."""
    pts = np.asarray(points, float).reshape(-1, 3)
    pts = pts[np.isfinite(pts).all(1) & (pts[:, 2] > 0)]
    if len(pts) < 32:
        return None
    rng = np.random.default_rng(0)
    if len(pts) > 5000:
        pts = pts[rng.choice(len(pts), 5000, replace=False)]
    a, b, c = pts[rng.integers(len(pts), size=(3, 96))]
    normals = np.cross(b - a, c - a)
    normals /= np.maximum(1e-10, np.linalg.norm(normals, axis=1, keepdims=True))
    offsets = np.sum(normals * a, axis=1)
    tolerance = .008 * np.median(pts[:, 2])
    inliers = np.abs(pts @ normals.T - offsets) < tolerance
    valid = (np.abs(normals[:, 0]) < .35) & (np.abs(offsets) > tolerance)
    best = inliers[:, (inliers.sum(0) * valid).argmax()]
    if not valid.any() or best.mean() < .35:
        return None
    center = pts[best].mean(0)
    normal = np.linalg.svd(pts[best] - center, full_matrices=False)[2][-1]
    if center @ normal > 0:
        normal = -normal
    if normal[1] > .05 or normal[2] > .2:
        return None
    return normal, float(-center @ normal), float(best.mean())


def _basis(normal, K, box_mask=None):
    """OpenCV view rotation. Align XY to the observed foot of a fixed box."""
    right = np.cross([0., 0., 1.], normal)
    if np.linalg.norm(right) < 1.e-5:
        right = np.array([1., 0., 0.])
    right /= np.linalg.norm(right)
    forward = np.cross(normal, right)
    if box_mask is not None:
        x = np.flatnonzero(box_mask.any(0))
        if len(x) >= 24:
            # A cuboid's lower contour consists of up to two straight edges.
            y = len(box_mask) - 1 - box_mask[::-1, x].argmax(0)
            rays = np.stack([x, y, np.ones(len(x))], -1) @ np.linalg.inv(K).T
            down = -rays @ normal
            if (down > .02).all():
                foot = rays / down[:, None]
                span = len(x) // 5
                segment = foot[span:] - foot[:-span]
                angles = np.arctan2(segment @ forward, segment @ right)
                # Opposite and orthogonal edges vote for the same basis.
                vote = np.mean(np.exp(4j * angles))
                if np.abs(vote) > .65:
                    angle = np.angle(vote) / 4
                    right = np.cos(angle) * right + np.sin(angle) * forward
                    forward = np.cross(normal, right)
    return np.stack([right, forward, normal], axis=1)


def _reference(source, objects, tracks, index, points, intrinsics, size):
    w, h = size
    focal = float(np.mean([intrinsics[0, 0] * w, intrinsics[1, 1] * h]))
    if not np.isfinite(focal) or not .15 * h < focal < 16 * h:
        raise ValueError("Invalid normalized MoGe intrinsics")
    K = np.array([[focal, 0, (w - 1) / 2], [0, focal, (h - 1) / 2], [0., 0., 1.]])
    floor = np.zeros((h, w), bool)
    boxes = []
    for k, obj in objects.items():
        if k not in tracks or tracks[k][index]["status"] != "visible":
            continue
        if obj["shape"] == "plane":
            floor |= _visible_mask(source, k, tracks[k][index], size)
        elif obj["shape"] == "box" and not obj["dynamic"] and obj["resting_on"]:
            boxes.append(_visible_mask(source, k, tracks[k][index], size))
    if not floor.any():
        floor[3*h//4:] = True
    ground = _ground(points[floor] * [-1., -1., 1.])
    if ground is None:
        # Explicit weak prior when a narrow, reflective or untracked ground
        # prevents fitting a plane. The optimizer still uses the silhouettes.
        depth = points[..., 2]
        valid = depth[np.isfinite(depth) & (depth > 0)]
        if not len(valid):
            raise ValueError("Empty source point map")
        angle = np.deg2rad(15.)
        ground = (np.array([0., -np.cos(angle), -np.sin(angle)]),
                  float(np.median(valid) * np.sin(angle)), 0.)
    normal, height, inliers = ground
    rotation = _basis(normal, K, max(boxes, key=np.count_nonzero, default=None))
    return rotation, K, height, inliers


def _depth_scale(reference, current):
    """Transfer scale using the same fixed-camera pixels in both depth maps."""
    valid = np.isfinite(reference) & np.isfinite(current) & (reference > 0) & (current > 0)
    if valid.sum() < 32:
        raise ValueError("Insufficient shared pixels for inter-frame depth calibration")
    return float(np.median(reference[valid] / current[valid]))


def _vessel(size, section, fraction):
    """Approximate an upright open vessel with a floor, inner wall and rim."""
    x, y, h = np.asarray(size, float) / 2
    wall = .1 * min(x, y, h)
    if section == "round":
        angles = np.arange(32) * (2 * np.pi / 32)
        outline = np.column_stack([np.cos(angles), np.sin(angles)])
    else:
        outline = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    n = len(outline)
    outer, inner = outline * [x, y], outline * [x-wall, y-wall]
    rings = [(outer, -h), (outer, h), (inner, h), (inner, -h+wall)]
    vertices = np.vstack([np.column_stack((xy, np.full(n, z))) for xy, z in rings])
    faces = []
    for j in range(3):
        for i in range(n):
            a, b = j*n + i, j*n + (i+1) % n
            faces.extend([(a, b, b+n), (a, b+n, a+n)])
    for i in range(1, n-1):
        faces.extend([(0, i+1, i), (3*n, 3*n+i, 3*n+i+1)])
    height = (2*h - wall) * fraction
    volume = np.array([2*(x-wall), 2*(y-wall), height])
    return vertices, faces, volume, -h + wall + height / 2


def _fill_cloud(path, size, section, color, liquid):
    """Approximate a contained volume when only the vessel was segmented."""
    # Use a local, deterministic lattice so the renderer can bind the same
    # Gaussian IDs to the solver's material particles throughout the edit.
    counts = np.maximum(2, np.ceil(20 * size / max(size)).astype(int))
    axes = [((np.arange(n) + .5) / n - .5) for n in counts]
    points = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    if section == "round":
        points = points[np.square(points[:, :2]).sum(axis=1) <= .25]
    n = len(points)
    covariance = np.diag(np.square(.57 * size / counts)).astype(np.float32)
    np.savez(path, means=(points * size).astype(np.float32),
             covariances=np.broadcast_to(covariance, (n, 3, 3)),
             colors=np.broadcast_to(np.asarray(color, np.float32), (n, 3)),
             opacities=np.full(n, .07 if liquid else .5, np.float32))
    return n


def _place_contents(objects, assets, source):
    """Use separate collision geometry so the reconstructed vessel cannot be a solid plug."""
    for obj in objects.values():
        if "fill" not in obj:
            continue
        import trimesh
        fill = obj["fill"]
        vessel = objects[fill["container"]]
        verts, faces, size, dz = _vessel(vessel["size"], fill["section"], fill["fraction"])
        shell = trimesh.Trimesh(verts, faces, process=False)
        if not shell.is_volume:
            raise ValueError("Invalid vessel collision geometry")
        volume = (trimesh.creation.cylinder(radius=.5, height=1., sections=32)
                  if fill["section"] == "round" else trimesh.creation.box())
        volume.apply_scale(size)
        if not obj.get("asset"):
            # No independent SAM mask (common for transparent water). Use
            # the observed surface color and the registered cavity, never a
            # copy of the vessel's mesh, splats or motion measurements.
            stem = f"fill_{obj['id']}"
            count = _fill_cloud(assets / (stem + ".npz"), size, fill["section"],
                                obj.pop("surface_color"), obj["simulation_material"] == "liquid")
            obj.update(asset=str(source / "assets" / (stem + ".npz")), mesh=stem,
                       size=size.tolist(), reconstruction=dict(proxy="cavity", gaussians=count))
        for body, mesh in ((vessel, shell), (obj, volume)):
            filename = Path(body["mesh"]).stem + "_collision.obj"
            mesh.export(assets / filename)
            body.update(shape="mesh", mesh=str(source / "assets" / filename))
        vessel["hollow"] = True
        vessel["cavity"] = dict(section=fill["section"], half_widths=(size[:2]/2).tolist(),
                                bottom=float(dz - size[2]/2), rim=float(vessel["size"][2]/2))
        obj["asset_scale"] = (size / np.asarray(obj["size"])).tolist()
        obj.update(size=size.tolist(), position=(np.asarray(vessel["position"]) + [0., 0., dz]).tolist())


def _priors(objects, observations, K, rotation, height):
    """Use GPT size priors to anchor the otherwise unobservable metric scale."""
    anchors = {k: max(objects[k]["size_m"]) / obs.size.max()
               for k, obs in observations.items() if objects[k].get("size_m")}
    meters = float(np.median(list(anchors.values()))) if anchors else 1.2 / height
    eye = np.array([0., 0., height * meters])
    for name, obj in objects.items():
        if name not in observations:
            obj.update(size=[10., 10., .01], position=[0., 0., 0.], depth=float(eye[2]))
            continue
        obs = observations[name]
        ray = rotation.T @ np.linalg.solve(K, [*obs.bounds.mean(0), 1])
        depth = obs.center[2] * meters
        size = obs.size * anchors.get(name, meters)
        if obj["resting_on"] and objects[obj["resting_on"]]["shape"] == "plane" and ray[2] < -.01:
            candidate = (eye[2] - size[2] / 2) / -ray[2]
            if .5 * depth < candidate < 2 * depth:
                depth = candidate
        if not np.isfinite(depth) or depth <= 0:
            raise ValueError(f"{name}: invalid SAM 3D center")
        obj.update(position=(eye + ray * depth).tolist(), size=size.tolist(),
                   depth=float(depth * np.linalg.norm(ray)))
    return dict(scale_source="gpt_size_m" if anchors else "camera_height_prior_1.2m",
                scale_anchors={k: float(v) for k, v in anchors.items()},
                nominal_meters_per_unit=meters)


def reconstruct(job, model=None):
    from ..genesis_reconstruction import _observe, _register, _export

    source, out = Path(job["source"]).resolve(), Path(job["out"]).resolve()
    info, inventory, plan = (read(source / f"{f}.json") for f in ("frames", "inventory", "scene_plan"))
    focused = job.get("focused", False)
    observations_dir = Path(job["tracks_source"]) if focused and job.get("tracks_source") else source
    raw = read(observations_dir / "tracks.json")
    keyframes = raw.get("focused_keyframes", {}) if focused else {}
    size = (info["width"], info["height"])
    width = job["width"]
    canvas = (width, width * 9 // 16)
    ratio = width / size[0]
    if width % 16 or abs(ratio * size[1] - canvas[1]) > .5:
        raise ValueError("Expected a square-pixel 16:9 source and draft width divisible by 16")
    tracks = defaultdict(dict)
    for row in raw["tracks"]:
        tracks[row["id"]][row["frame_index"]] = row
    objects = {obj["id"]: obj.copy() for obj in plan["objects"]}
    visual = {obj["id"]: obj for obj in inventory["objects"]}
    if set(visual) != set(objects):
        raise ValueError("Inconsistent source inventory and physical plan")
    planes = [k for k, v in objects.items() if v["shape"] == "plane"]
    if len(planes) > 1:
        raise ValueError("Multiple ground planes require an explicit finite collision proxy")
    if not planes:
        name = next(f"support_{n}" for n in range(len(objects)+1) if f"support_{n}" not in objects)
        objects[name] = dict(id=name, shape="plane", dynamic=False, role="fixed", resting_on=None,
                             material_candidates=["unknown"], inferred_ground=True)
    selected = defaultdict(list)
    for k, obj in objects.items():
        obs = visual.get(k, {})
        obj.update(description=obs.get("appearance", "ground support"),
                   material=obj["material_candidates"][0], reconstruct=obj["shape"] != "plane")
        if obj["reconstruct"]:
            if "fill" in obj and not any(r["status"] == "visible" for r in tracks[k].values()):
                image = _image(source, obs["keyframe"])
                bounds = np.array(obs["bbox_2d"]) * np.tile(size, 2) / 1000
                x, y = np.floor(bounds[:2]).astype(int)
                r, b = np.ceil(bounds[2:]).astype(int)
                obj["surface_color"] = (np.median(image[y:b, x:r], axis=(0, 1)) / 255).tolist()
                obj["keyframe"] = obs["keyframe"]
                continue
            # A separately validated observation avoids mixed early silhouettes
            # when a moving body first emerges from behind an attached object.
            if k in keyframes:
                obj["keyframe"] = keyframes[k]
                if tracks[k].get(obj["keyframe"], {}).get("status") != "visible":
                    raise ValueError(f"{k}: missing focused keyframe")
            else:
                obj["keyframe"] = _keyframe(observations_dir, obj, tracks[k].values(), size)
            selected[obj["keyframe"]].append(k)
    if not selected:
        raise ValueError("No reconstructable source objects")
    assets = out / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    indices = sorted(set(np.linspace(0, len(info["frames"])-1, 17, dtype=int).tolist()) | set(selected))
    coverage = _plate(observations_dir, {k: tracks[k] for k, v in objects.items() if v["reconstruct"]},
                      size, indices, canvas, out)
    model = model if model is not None else load_model(job["config"])
    pipeline = model._pipeline
    observations, factors = {}, {}
    with TemporaryDirectory(dir=out) as tmp:
        # Fixed camera: use a common focal length and an up axis from the
        # first frame. Other keyframes can differ by a monocular depth scale.
        for i in sorted(set(selected) | {0}):
            image = _image(source, i)
            with pipeline.device:
                rgba = model.merge_mask_to_rgba(image, np.ones(size[::-1], bool))
                prediction = pipeline.compute_pointmap(rgba)
            pointmap = prediction["pointmap"].permute(1, 2, 0).contiguous()
            xyz = _array(pointmap)
            depth = xyz[..., 2]
            if i == 0:
                reference = depth.copy()
                rotation, native_K, height, inliers = _reference(
                    observations_dir, objects, tracks, i, xyz, _array(prediction["intrinsics"]), size)
                K = native_K * ratio
                K[2, 2] = 1
                K[:2, 2] += (ratio - 1) / 2
            factor = _depth_scale(reference, depth)
            for k in selected[i]:
                print(f"SAM 3D Objects: {k}, frame {i}", flush=True)
                mask = _visible_mask(observations_dir, k, tracks[k][i], size)
                result = model(image, mask, seed=job["seed"], pointmap=pointmap)
                obs = _observe(objects[k], result, mask, depth, rotation, ratio,
                               np.zeros(2), Path(tmp) / f"{len(observations)}.npz")
                del result
                observations[k] = replace(obs, size=obs.size * factor, center=obs.center * factor,
                                          vertices=obs.vertices * factor,
                                          surface_depth=obs.surface_depth * factor
                                          if obs.surface_depth is not None else None)
                factors[k] = factor
            del pointmap, prediction
        prior = _priors(objects, observations, K, rotation, height)
        frame = np.array([[0., 0.], canvas]) - .5
        positions, sizes, scales, view, calibration = _register(objects, observations, rotation, K, frame)
        for index, (k, obj) in enumerate(objects.items()):
            obj.update(position=positions[k].tolist(), size=sizes[k].tolist(),
                       asset=None, mesh=None, ply=None, glb=None)
            if k in observations:
                data = _export(observations[k], scales[k] * factors[k], assets / f"object_{index:03d}")
                # Stage.publish moves these assets to the permanent source directory.
                for key in ("asset", "mesh", "ply", "glb"):
                    data[key] = str(source / "assets" / Path(data[key]).name)
                obj.update(data)
                obj["depth"] = float(np.linalg.norm(positions[k] + rotation.T @ view[:3, 3]))
    _place_contents(objects, assets, source)
    camera = dict(width=canvas[0], height=canvas[1], fps=info["fps"], frames=len(info["frames"]),
                  K=K.tolist(), view=view.tolist(), camera_position=(-rotation.T @ view[:3, 3]).tolist(),
                  camera_pitch=float(np.degrees(np.arcsin(-rotation[2, 2]))),
                  fov_y=float(np.degrees(2*np.arctan(canvas[1]/(2*K[1, 1])))),
                  source_K=native_K.tolist(), source_size=list(size), depth_scales=factors,
                  meters_per_sam_unit=calibration, ground_inliers=inliers, calibration=prior,
                  background=str(source / "background.png"), inpaint_fraction=coverage)
    scene = dict(camera, objects=list(objects.values()), constraints=plan["contact_chain"],
                 motion=" ".join(f'{k}: {v["motion"]}' for k, v in visual.items()))
    write_json(out / "camera.json", camera)
    write_json(out / "scene_assets.json", scene)


if __name__ == "__main__":
    reconstruct(json.load(sys.stdin))
