"""Build PhysCoder observations from one tracked source, in the SAM 3D environment.

Run from the SAM 3D checkout with the project on PYTHONPATH:
    python -m code2image.bench.physcoder_cache SOURCE VIDEO_DIR CONFIG
"""

from collections import defaultdict
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image

from ..runtime import write_json
from ..sam3d_backend import _array, _mask, load_model
from ..video_edit.assets import _depth_scale, _image, _keyframe, _visible_mask
from ..video_edit.cache import read


WIDTH, HEIGHT = 512, 288
SIZE = (WIDTH, HEIGHT)


def _motion(rows):
    """Measure sustained changes in the silhouette, ignoring isolated mask jumps."""
    boxes = np.asarray([row["bbox_px"] for row in rows], float)
    wh = boxes[:, 2:] - boxes[:, :2]
    centers = boxes[:, :2] + wh / 2
    samples = np.column_stack((centers, wh / 2))
    span = np.percentile(samples, 95, axis=0) - np.percentile(samples, 5, axis=0)
    return np.linalg.norm(span) / max(32, np.median(np.linalg.norm(wh, axis=1)))


def _observations(source, size, count):
    objects = {obj["id"]: {"shape": "mesh", **obj} for obj in read(source / "inventory.json")["objects"]}
    for filename in ("scene_plan.json", "scene_assets.json"):
        if (source / filename).is_file():
            for obj in read(source / filename)["objects"]:
                if obj["id"] in objects:
                    objects[obj["id"]].update(obj)
    tracks = defaultdict(list)
    for row in read(source / "tracks.json")["tracks"]:
        if row["status"] == "visible":
            tracks[row["id"]].append(row)

    support = next((k for k, obj in objects.items() if obj["shape"] == "plane"), None)
    if not support:
        support = next((k for k in tracks if k in {"ground", "floor", "ground_plane"}), None)
    masks, bodies, motion = {}, [], {}
    for name, obj in objects.items():
        rows = tracks[name]
        if not rows:
            continue
        mask = np.zeros((count, HEIGHT, WIDTH), bool)
        for row in rows:
            m = _visible_mask(source, name, row, size)
            mask[row["frame_index"]] = cv2.resize(m.astype(np.uint8), SIZE, interpolation=cv2.INTER_NEAREST)
        if mask.sum(axis=(1, 2)).max() < 10:
            continue  # PhysCoder needs at least ten points for its initial scale.
        i = len(bodies)
        key = f"body_{i:03d}"
        if name == support:
            role, anchor = "support", int(mask.sum(axis=(1, 2)).argmax())
        else:
            motion[name] = _motion(rows)
            role = "dynamic" if obj.get("dynamic", motion[name] > .12) else "static"
            anchor = _keyframe(source, obj, rows, size)
        masks[key] = mask
        bodies.append(dict(index=i, key=key, label=name, role=role, keyframes=[anchor],
                           description=obj.get("appearance", name), mask=f"masks.npz:{key}",
                           mesh=None if role == "support" else f"meshes/{key}.obj"))

    if not motion:
        raise ValueError(f"{source}: no tracked body large enough for PhysCoder")
    if not any(b["role"] == "dynamic" for b in bodies):
        mover = max(motion, key=motion.get)
        next(b for b in bodies if b["label"] == mover)["role"] = "dynamic"
    if not any(b["role"] == "support" for b in bodies):
        # As in the project's camera registration, assume a lower ground band
        # when the inventory doesn't include a segmented ground plane.
        ground = np.zeros((count, HEIGHT, WIDTH), bool)
        ground[:, 3 * HEIGHT // 4:] = True
        for m in masks.values():
            ground &= ~m
        if not ground.any():
            raise ValueError(f"{source}: no exposed ground for PhysCoder")
        i = len(bodies)
        key = f"body_{i:03d}"
        masks[key] = ground
        label = next(f"ground_{j}" for j in range(len(objects) + 1) if f"ground_{j}" not in objects)
        bodies.append(dict(index=i, key=key, label=label, role="support", keyframes=[0],
                           description="Unmasked lower ground region", mask=f"masks.npz:{key}", mesh=None))
    return objects, bodies, masks


def _unit_mesh(target, existing=None, generated=None):
    """PhysCoder estimates pose and metric scale itself. Keep only local shape."""
    import open3d as o3d
    import trimesh

    if existing:
        mesh = o3d.io.read_triangle_mesh(str(existing))
    else:
        mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(_array(generated.vertices)),
                                         o3d.utility.Vector3iVector(generated.faces.detach().cpu().numpy()))
    mesh.remove_duplicated_vertices().remove_degenerate_triangles().remove_duplicated_triangles()
    if len(mesh.triangles) > 6000:
        mesh = mesh.simplify_quadric_decimation(6000)
    mesh.remove_unreferenced_vertices()
    if not len(mesh.triangles):
        raise ValueError(f"Empty mesh for {target}")
    vertices = np.asarray(mesh.vertices)
    vertices -= (vertices.max(0) + vertices.min(0)) / 2
    vertices /= np.ptp(vertices, axis=0).max()
    trimesh.Trimesh(vertices, np.asarray(mesh.triangles), process=False).export(target)


def build(source, video_dir, config):
    info = read(source / "frames.json")
    size = (info["width"], info["height"])
    count, fps = len(info["frames"]), info["fps"]
    frames, root = video_dir / "frames", video_dir / "Z"
    rec = root / "reconstruction"
    for folder in (frames, rec, root / "meshes"):
        folder.mkdir(parents=True, exist_ok=True)
    objects, bodies, masks = _observations(source, size, count)
    np.savez_compressed(root / "masks.npz", **masks)
    model = load_model(config)
    pipeline = model._pipeline
    missing = defaultdict(list)
    moving = np.zeros((count, HEIGHT, WIDTH), bool)
    for body in bodies:
        if body["role"] == "support":
            continue
        if body["role"] == "dynamic":
            moving |= masks[body["key"]]
        path = objects[body["label"]].get("mesh")
        existing = source / "assets" / Path(path).name if path else None
        if existing and existing.is_file():
            _unit_mesh(root / body["mesh"], existing=existing)
        else:
            missing[body["keyframes"][0]].append(body)

    names, focals = [], []
    depths = np.empty(moving.shape, np.float32)
    images = np.empty((*depths.shape, 3), np.float32)
    for t in range(count):
        image = _image(source, t)
        small = cv2.resize(image, SIZE, interpolation=cv2.INTER_AREA)
        names.append(f"../frames/obs_{t:03d}_frame_{t:03d}.png")
        Image.fromarray(small).save(root / names[-1])
        images[t] = small / 255.
        with pipeline.device:
            rgba = model.merge_mask_to_rgba(image, np.ones(size[::-1], bool))
            prediction = pipeline.compute_pointmap(rgba)
        xyz = prediction["pointmap"].permute(1, 2, 0).contiguous()
        for body in missing[t]:
            mask = _mask(source / "masks" / body["label"] / f"{t:05d}.png", size)
            output = model(image, mask, seed=42, pointmap=xyz)
            _unit_mesh(root / body["mesh"], generated=output["mesh"][0])
            del output
        K = _array(prediction["intrinsics"])
        focals.extend((K[0, 0] * WIDTH, K[1, 1] * HEIGHT))
        depth = cv2.resize(_array(xyz[..., 2]), SIZE, interpolation=cv2.INTER_NEAREST)
        depth[~np.isfinite(depth) | (depth <= 0)] = np.nan
        if t:
            fixed = ~(moving[0] | moving[t])
            overlap = fixed & np.isfinite(depths[0]) & np.isfinite(depth)
            if overlap.sum() >= 32:
                depth *= _depth_scale(depths[0][overlap], depth[overlap])
            else:
                depth *= _depth_scale(depths[0], depth)
        depths[t] = depth
        del xyz, prediction

    # Use one pinhole camera for all observations. Its OpenCV coordinates
    # define world_raw until PhysCoder fits the support and gravity.
    f = float(np.nanmedian(focals))
    K = np.array([[f, 0, (WIDTH-1)/2], [0, f, (HEIGHT-1)/2], [0, 0, 1.]])
    intrinsics = np.repeat(K[None], count, axis=0)
    extrinsics = np.repeat(np.eye(4)[None], count, axis=0)
    np.savez(root / "camera.npz", intrinsics=intrinsics, extrinsics=extrinsics)
    v, u = np.indices((HEIGHT, WIDTH), dtype=np.float32)
    rays = np.stack(((u - K[0, 2])/f, (v - K[1, 2])/f, np.ones_like(u)), -1).astype(np.float32)
    np.save(rec / "world_points.npy", depths[..., None] * rays)
    np.save(rec / "world_points_conf.npy", np.isfinite(depths).astype(np.float32))
    np.save(rec / "images.npy", images)
    np.save(rec / "intrinsic.npy", intrinsics)
    np.save(rec / "extrinsic.npy", extrinsics)
    np.save(rec / "frame_indices.npy", np.arange(count))
    write_json(rec / "meta.json", dict(model="SAM 3D Objects pointmap, fixed camera, tracked SAM masks"))
    write_json(root / "z.json", dict(
        format="physcoder-z/1", video_id=1, dataset="phycove", fps=fps, time_scale=1.,
        n_obs=count, n_obs_source=count, image_hw=[HEIGHT, WIDTH], clip_seconds=count/fps,
        frame_indices=list(range(count)), observation_times=(np.arange(count)/fps).tolist(),
        camera="camera.npz", camera_frame="world_raw", masks="masks.npz", frames=names, bodies=bodies,
        point_map="reconstruction/world_points.npy", point_conf="reconstruction/world_points_conf.npy",
        images="reconstruction/images.npy", reconstruction_meta="reconstruction/meta.json"))


if __name__ == "__main__":
    build(*map(Path, sys.argv[1:]))
