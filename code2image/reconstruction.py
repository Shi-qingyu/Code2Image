"""Register SAM 3D Objects reconstructions to a metric rigid scene."""

from dataclasses import asdict, replace
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image

from . import sam3d_backend, segmentation
from .appearance import Cloud
from .geometry import camera_matrices, rotation
from .physics import validate_placement
from .pipeline import write_json
from .ply import load_ply
from .scene import parse_scene


def add_options(parser):
    group = parser.add_argument_group("SAM 3D Objects (one image + prompt or scene)")
    group.add_argument("--sam3d", action="store_true", help="reconstruct and register rigid objects")
    root = Path(__file__).resolve().parents[1]
    repo = root / "third_party/sam-3d-objects"
    group.add_argument("--sam3d-repo", type=Path, default=os.getenv("SAM3D_REPO", repo))
    group.add_argument("--sam3d-config", type=Path, default=os.getenv("SAM3D_CONFIG"),
                       help="pipeline.yaml (default: <repo>/checkpoints/hf/pipeline.yaml)")
    python = Path(os.getenv("SAM3D_ENV", root / ".venv-sam3d")) / "bin/python"
    group.add_argument("--sam3d-python", default=os.getenv("SAM3D_PYTHON") or (
        str(python) if os.getenv("SAM3D_ENV") or python.is_file() else sys.executable))
    group.add_argument("--sam3-model", default=os.getenv("SAM3_MODEL", str(segmentation.DEFAULT_SAM3)))
    group.add_argument("--sam3-python", default=os.getenv("SAM3_PYTHON"))
    group.add_argument("--mask", action="append", default=[], metavar="ID=PATH",
                       help="use an instance mask instead of running SAM 3 for this object")
    group.add_argument("--sam3d-cloud", action="append", default=[], metavar="ID=PATH",
                       help="reuse a camera-oriented reconstruction before metric registration")


def split_plan(data):
    """Keep reconstruction annotations out of the strict, replayable scene schema."""
    objects = data.get("objects")
    if not isinstance(objects, list) or not all(isinstance(o, dict) for o in objects):
        raise ValueError("expected a list of scene objects")
    clean = [{k: v for k, v in obj.items() if k not in ("bbox_2d", "resting_on")}
             for obj in objects]
    scene = parse_scene(dict(data, objects=clean))
    boxes, supports = {}, {}
    names = {obj.id for obj in scene.objects}
    for raw in objects:
        name = raw["id"]
        if "bbox_2d" in raw:
            segmentation.pixel_box(raw["bbox_2d"], (1, 1))
            boxes[name] = raw["bbox_2d"]
        if "resting_on" in raw:
            base = raw["resting_on"]
            if not isinstance(base, str) or base not in names or base == name:
                raise ValueError(f"{name}: invalid resting_on target {base!r}")
            supports[name] = base
    return scene, boxes, supports


def _bounds(parts, R):
    """Exact axis-aligned extents of the whole proxy in the requested axes."""
    centers = np.array([R @ g.position for g in parts])
    extents = np.array([g.scale if g.shape == "sphere" else
                        np.abs(R @ rotation(g.rotation)) @ g.scale for g in parts])
    return (centers - extents).min(0), (centers + extents).max(0)


def register_cloud(obj, cloud, world_to_camera):
    """Use the planned metric size and the reconstruction's aspect ratios.

    A single box is refitted in its own axes. For a compound collider preserve
    the authored geometry and fit the visual cloud to the overall bounds.
    """
    parts = obj.gaussians
    axes = rotation(parts[0].rotation) if len(parts) == 1 else np.eye(3)
    camera_to_local = (world_to_camera @ rotation(obj.rotation)).T
    local = cloud.transform(np.zeros(3), camera_to_local)
    visible = local.opacities >= 1 / 255
    if not visible.any():
        raise ValueError(f"{obj.id}: no visible Gaussians in reconstruction")
    # Ignore isolated floaters when estimating the center and scale, without
    # distorting or clipping the full-resolution visual asset.
    points = local.means[visible] @ axes
    low, high = np.quantile(points, [0.005, 0.995], axis=0)
    half = (high - low) / 2
    if half.max() <= 1e-10:
        raise ValueError(f"{obj.id}: reconstruction has no measurable extent")
    proxy_min, proxy_max = _bounds(parts, axes.T)
    scale = float(np.max(proxy_max - proxy_min) / (2 * half.max()))
    offset = axes @ ((proxy_min + proxy_max) / 2 - scale * (low + high) / 2)
    if len(parts) == 1 and parts[0].shape == "box":
        if half.min() <= 1e-10:
            raise ValueError(f"{obj.id}: cannot fit a 3D box to a flat reconstruction")
        part = replace(parts[0], scale=tuple((half * scale).tolist()))
        obj = replace(obj, gaussians=(part,))
    fitted = replace(local, means=local.means * scale + offset,
                     covariances=local.covariances * scale**2)
    transform = {"camera_to_local": camera_to_local.tolist(), "meters_per_unit": scale,
                 "offset_m": offset.tolist(), "count": len(points), "total": len(local.means)}
    return obj, fitted, transform


def _align_center(obj, box, size, scene, view, K):
    """Backproject the instance center at planned depth, fitting the image without cropping."""
    width, height = size
    left, top, right, bottom = segmentation.pixel_box(box, size)
    delta = np.array([left + right - width, top + bottom - height]) / 2
    uv = K[:2, 2] + delta * min(scene.width / width, scene.height / height)
    R = view[:3, :3]
    lo, hi = _bounds(obj.gaussians, rotation(obj.rotation))
    center = np.asarray(obj.position) + (lo + hi) / 2
    depth = (R @ center + view[:3, 3])[2]
    if depth <= 0:
        raise ValueError(f"{obj.id}: planned object center is behind camera")
    ray = np.linalg.solve(K, [*uv, 1])
    position = R.T @ (depth * ray - view[:3, 3]) - (lo + hi) / 2
    return replace(obj, position=tuple(position.tolist()))


def place_objects(scene, supports):
    """Snap explicit resting contacts to horizontal tops, bottom to top."""
    objects = {obj.id: obj for obj in scene.objects}
    pending = dict(supports)
    while pending:
        ready = [name for name, base in pending.items() if base not in pending]
        if not ready:
            raise ValueError(f"cycle in resting_on: {sorted(pending)}")
        for name in ready:
            obj, base = objects[name], objects[pending.pop(name)]
            bottom, _ = _bounds(obj.gaussians, rotation(obj.rotation))
            _, top = _bounds(base.gaussians, rotation(base.rotation))
            z = float(base.position[2] + top[2] - bottom[2])
            objects[name] = replace(obj, position=(*obj.position[:2], z))
    placed = replace(scene, objects=tuple(objects.values()))
    validate_placement(placed, supports)
    return placed


def instance_inputs(args, data, out, assets):
    """Resolve which object IDs actually need segmentation and reconstruction."""
    masks, cached = args.mask, args.sam3d_cloud
    scene, boxes, supports = split_plan(data)
    targets = (boxes.keys() - assets.keys()) | masks.keys() | cached.keys()
    known = {o.id for o in scene.objects}
    unknown = (targets | assets.keys()) - known
    if unknown:
        raise ValueError(f"unknown object IDs: {sorted(unknown)}")
    if masks.keys() & cached.keys() or targets & assets.keys():
        raise ValueError("conflicting mask, reconstruction or pre-aligned asset for the same ID")
    missing = {o.id for o in scene.objects if o.mass > 0} - targets - assets.keys()
    if missing or not (targets or assets):
        raise ValueError(f"SAM 3D needs bbox_2d, --mask or --sam3d-cloud for moving objects: "
                         f"{sorted(missing or known)}")
    pending = {o.id: boxes.get(o.id) for o in scene.objects
               if o.id in targets and o.id not in cached}
    # A subset of a previous run will have different contiguous output indices.
    # Never let new object_000.npz overwrite an input from the original run.
    for path in (*assets.values(), *cached.values()):
        source = path.resolve(strict=True)
        if source.parent == (out / "registered").resolve() or (
                pending and source.parent == (out / "raw").resolve()):
            raise ValueError(f"choose a different --out to protect the input cloud {source}")
    return scene, boxes, supports, pending


def build_scene(args, data, out, assets, *, progress=None):
    """Return the registered scene and assets, or stop after the requested mask export."""
    scene, boxes, supports, pending = instance_inputs(args, data, out, assets)
    device = args.devices[0] if args.devices else None
    raw = dict(args.sam3d_cloud)
    prepared = {}
    if pending:
        if not args.masks_only:
            sam3d_backend.installation(args.sam3d_repo, args.sam3d_config, args.sam3d_python)
        if progress:
            progress("segmentation")
        prepared = segmentation.prepare_masks(
            args.image, pending, out / "masks", masks=args.mask, model=args.sam3_model,
            python=args.sam3_python or segmentation.default_python(device),
            cuda_visible_devices=device or "")
        write_json(out / "masks/index.json", {
            "image": str(args.image),
            "objects": {name: {"file": path.name, "bbox_2d": pending[name]}
                        for name, path in prepared.items()}})
        if args.masks_only:
            return None
        if progress:
            progress("reconstruction")
        raw.update(sam3d_backend.reconstruct(
            args.image, prepared, out / "raw", repo=args.sam3d_repo, config=args.sam3d_config,
            python=args.sam3d_python, seed=scene.seed, device=device or ""))

    if progress:
        progress("registration")
    view, K = camera_matrices(scene)
    with Image.open(args.image) as image:
        size = image.size
    result = dict(assets)
    objects, records = [], {}
    folder = out / "registered"
    folder.mkdir(exist_ok=True)
    for i, obj in enumerate(scene.objects):
        name = obj.id
        if name in raw:
            path = raw[name]
            cloud = load_ply(path) if path.suffix.lower() == ".ply" else Cloud.load(path)
            obj, fitted, record = register_cloud(obj, cloud, view[:3, :3])
            if name in boxes:
                obj = _align_center(obj, boxes[name], size, scene, view, K)
            result[name] = folder / f"object_{i:03d}.npz"
            np.savez(result[name], means=fitted.means, covariances=fitted.covariances,
                     colors=fitted.colors, opacities=fitted.opacities)
            records[name] = dict(record, raw=str(path.resolve()), asset=str(result[name]),
                                 mask=str(prepared[name]) if name in prepared else None,
                                 bbox_2d=boxes.get(name))
        objects.append(obj)
    scene = place_objects(replace(scene, objects=tuple(objects)), supports)
    # Revalidate the derived dimensions and poses, including the normal scene limits.
    parse_scene(asdict(scene))
    write_json(out / "registration.json", dict(image=str(args.image.resolve()), size=size,
                                               objects=records, resting_on=supports))
    return scene, result
