"""SAM 3D worker for a single Genesis scene. Run in the SAM 3D environment.

All instances share the same depth map, camera and metric calibration. Assets
are centered on their rigid bodies, with their first-frame orientations baked
in. Genesis can therefore start every body at the identity rotation.
"""

from dataclasses import dataclass
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image
from plyfile import PlyData, PlyElement
from scipy.optimize import least_squares
import trimesh

from .sam3d_backend import _array, _mask, _rotations, load_model


@dataclass
class Observation:
    staged: Path
    bounds: np.ndarray                 # mask bounds in output pixels
    size: np.ndarray                   # oriented body extents in SAM scene units
    center: np.ndarray                 # SAM prediction in OpenCV camera axes
    vertices: np.ndarray               # centered vertices in camera axes
    surface_depth: float | None        # median visible depth from the point map
    pose: dict


def _camera(plan, width, height):
    # World X right, Y forward, Z up. Camera X right, Y down, Z forward.
    angle = np.deg2rad(plan["camera_pitch"])
    c, s = np.cos(angle), np.sin(angle)
    rotation = np.array([[1., 0., 0.], [0., -s, -c], [0., c, -s]])
    f = 0.5 * height / np.tan(np.deg2rad(plan["fov_y"]) / 2)
    K = np.array([[f, 0., (width - 1) / 2], [0., f, (height - 1) / 2], [0., 0., 1.]])
    return rotation, K


def _background(job, image, foreground, ratio, pad, target):
    if job.get("background"):
        with Image.open(job["background"]) as plate:
            rgb = np.array(plate.convert("RGB"))
        if rgb.shape != image.shape:
            rgb = cv2.resize(rgb, image.shape[1::-1], interpolation=cv2.INTER_AREA)
    else:
        radius = max(2, round(min(image.shape[:2]) * 0.005))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
        holes = cv2.dilate(foreground.astype(np.uint8), kernel)
        rgb = cv2.inpaint(image, holes, radius, cv2.INPAINT_TELEA)
    # Center-to-center mapping for OpenCV's integer pixel coordinates.
    x, y = pad + (ratio - 1) / 2
    transform = np.array([[ratio, 0., x], [0., ratio, y]])
    canvas = cv2.warpAffine(rgb, transform, (job["width"], job["height"]))
    Image.fromarray(canvas).save(target)


def _observe(obj, output, mask, depth, rotation, ratio, pad, staged):
    from pytorch3d.transforms import matrix_to_quaternion, quaternion_multiply

    # Meta uses row vectors p @ R in the PyTorch3D camera (+left, +up).
    # Use the decoder's original vertices: the preview GLB is already Y-up.
    flip = np.diag([-1., -1., 1.])
    q = _array(output["rotation"]).reshape(4)
    t = _array(output["translation"]).reshape(3)
    scale = float(_array(output["scale"]).mean())  # isotropic after pose decoding
    axes = rotation.T @ flip @ _rotations(q)[0].T
    mesh = output["mesh"][0]
    vertices = _array(mesh.vertices) @ axes.T * scale
    if not len(vertices) or not len(mesh.faces) or not np.isfinite(vertices).all():
        raise ValueError(f"{obj['id']}: SAM 3D returned an invalid mesh")
    lo, hi = vertices.min(0), vertices.max(0)
    mid = (lo + hi) / 2
    size = hi - lo
    if np.any(size <= 0) or scale <= 0 or not np.isfinite(t).all():
        raise ValueError(f"{obj['id']}: invalid SAM 3D pose or mesh bounds")
    if obj["shape"] == "sphere":
        size[:] = size.max()
    vertices -= mid
    center = flip @ t + rotation @ mid

    # Stage one object's data at a time so the joint fit retains neither GPU
    # tensors nor all of the full-resolution Gaussian clouds in host memory.
    gs = output["gs"]
    local_q = gs.get_rotation.float()
    world_q = quaternion_multiply(matrix_to_quaternion(local_q.new_tensor(axes)), local_q)
    np.savez(staged, vertices=vertices, faces=mesh.faces.detach().cpu().numpy(),
             rgba=output["glb"].visual.vertex_colors,
             means=_array(gs.get_xyz) @ axes.astype(np.float32).T * scale - mid.astype(np.float32),
             scales=_array(gs.get_scaling) * scale, quats=_array(world_q),
             dc=_array(gs.get_features)[:, 0], opacity=_array(gs.get_opacity).reshape(-1))

    rows, cols = np.nonzero(mask)
    edges = np.array([[cols.min(), rows.min()], [cols.max() + 1, rows.max() + 1]])
    bounds = edges * ratio + pad - 0.5
    z = depth[mask]
    z = z[np.isfinite(z) & (z > 0)]
    # Preserve extrema while bounding the cost of repeated projections.
    points = vertices @ rotation.T
    indices = np.r_[np.arange(0, len(points), max(1, len(points) // 2048)),
                    points.argmin(0), points.argmax(0)]
    pose = dict(rotation_wxyz=q.tolist(), translation=t.tolist(), scale=scale,
                model_to_body_axes=axes.tolist(), center_offset=mid.tolist())
    return Observation(staged, bounds, size, center, points[indices],
                       float(np.median(z)) if len(z) else None, pose)


def _support_order(objects):
    order = []
    pending = set(objects)
    while pending:
        ready = [name for name in objects if name in pending and
                 (not objects[name].get("resting_on") or objects[name]["resting_on"] in order)]
        if not ready:
            raise ValueError(f"Unknown or cyclic resting_on references for {sorted(pending)}")
        order.extend(ready)
        pending.difference_update(ready)
    return order


def _register(objects, observations, rotation, K, frame):
    """Fit image silhouettes and relative depths jointly with metric priors.

    The point map has a single unknown scale. Each object can deviate from
    that calibration to accommodate reconstruction and size estimation errors.
    Horizontal supports remove a degree of freedom, rather than changing the
    fitted height after solving for the camera.
    """
    order = _support_order(objects)
    initial_scale, eyes = {}, []
    for name, obs in observations.items():
        obj = objects[name]
        initial_scale[name] = max(obj["size"]) / obs.size.max()
        ray = np.linalg.solve(K, [*obs.bounds.mean(0), 1.])
        eyes.append(obj["position"] - rotation.T @ ray * (obj["depth"] / np.linalg.norm(ray)))
    if not eyes:
        raise ValueError("At least one reconstructed instance is required for registration")

    # Camera center, shared log scale, then each body's log scale and free axes.
    params = [*np.median(eyes, axis=0), np.median(np.log(list(initial_scale.values())))]
    offsets = {}
    for name in observations:
        obj = objects[name]
        offsets[name] = len(params)
        params.append(np.log(initial_scale[name]))
        params.extend(obj["position"][:2 if obj.get("resting_on") else 3])

    def layout(x):
        positions, sizes, scales = {}, {}, {}
        for name in order:
            obj = objects[name]
            base = obj.get("resting_on")
            pos = np.array(obj["position"], dtype=float)
            size = np.array(obj["size"], dtype=float)
            if name in observations:
                i = offsets[name]
                scales[name] = np.exp(x[i])
                size = observations[name].size * scales[name]
                n = 2 if base else 3
                pos[:n] = x[i + 1:i + 1 + n]
            elif obj["shape"] == "sphere":
                size[:] = size.max()
            if base:
                top = positions[base][2]
                if objects[base]["shape"] != "plane":
                    top += sizes[base][2] / 2
                    # Keep the center of mass over the finite support footprint.
                    radius = sizes[base][:2] * 0.49
                    origin = positions[base][:2]
                    pos[:2] = np.clip(pos[:2], origin - radius, origin + radius)
                pos[2] = top + size[2] / 2
            positions[name], sizes[name] = pos, size
        return positions, sizes, scales

    def residuals(x):
        eye, meters = x[:3], np.exp(x[3])
        positions, _, scales = layout(x)
        errors = []
        for name, obs in observations.items():
            obj, pos, scale = objects[name], positions[name], scales[name]
            center = rotation @ (pos - eye)
            points = center + obs.vertices * scale
            z = points[:, 2]
            uv = points[:, :2] / z[:, None].clip(min=0.001) * K[0, 0] + K[:2, 2]
            bounds = np.clip([uv.min(0), uv.max(0)], frame[0], frame[1])
            # Give small objects a pixel tolerance and larger ones a relative tolerance.
            tolerance = np.maximum(2., 0.04 * (obs.bounds[1] - obs.bounds[0]))
            errors.extend(((bounds - obs.bounds) / tolerance).ravel())
            errors.append(min(0., z.min() - 0.001) / 0.001)
            distance = obj["depth"]
            errors.extend((pos - obj["position"]) / max(0.1, distance * 0.2))
            errors.append((np.linalg.norm(center) / distance - 1) / 0.35)
            errors.append(np.log(scale / initial_scale[name]) / 0.12)
            errors.append(np.log(scale / meters) / 0.25)
            errors.extend((center - obs.center * meters) / (0.15 * distance))
            if obs.surface_depth is not None:
                # Visible pixels measure the near surface, not the body center.
                surface = np.quantile(z, 0.2)
                errors.append((surface - obs.surface_depth * meters) / (0.10 * distance))
        return errors

    fit = least_squares(residuals, params, loss="soft_l1", max_nfev=250)
    if not fit.success or not np.isfinite(fit.x).all():
        raise ValueError(f"Joint scene registration failed: {fit.message}")
    view = np.eye(4)
    view[:3, :3] = rotation
    view[:3, 3] = -rotation @ fit.x[:3]
    positions, sizes, scales = layout(fit.x)
    for name, obs in observations.items():
        near = view[2, :3] @ positions[name] + view[2, 3] + scales[name] * obs.vertices[:, 2].min()
        if near <= 0:
            raise ValueError(f"{name}: reconstructed geometry is behind the fitted camera")
    return positions, sizes, scales, view, float(np.exp(fit.x[3]))


def _write_ply(path, means, dc, opacity, scales, quats):
    """Standard 3DGS PLY has log scales, opacity logits, and wxyz rotations."""
    alpha = np.clip(opacity, 1e-7, 1 - 1e-7)
    fields = {"x": means[:, 0], "y": means[:, 1], "z": means[:, 2],
              "nx": 0., "ny": 0., "nz": 0.}
    fields.update({f"f_dc_{i}": values for i, values in enumerate(dc.T)})
    fields["opacity"] = np.log(alpha) - np.log1p(-alpha)
    fields.update({f"scale_{i}": np.log(values) for i, values in enumerate(scales.T)})
    fields.update({f"rot_{i}": values for i, values in enumerate(quats.T)})
    vertices = np.empty(len(means), dtype=[(key, "f4") for key in fields])
    for key, values in fields.items():
        vertices[key] = values
    PlyData([PlyElement.describe(vertices, "vertex")]).write(str(path))


def _export(obs, meters, base):
    with np.load(obs.staged) as data:
        mesh = trimesh.Trimesh(vertices=data["vertices"] * meters, faces=data["faces"],
                               vertex_colors=data["rgba"], process=False)
        means, scales = data["means"] * meters, data["scales"] * meters
        dc, opacity, quats = data["dc"], data["opacity"], data["quats"]
    if not len(means) or np.any(scales <= 0) or not all(
            np.isfinite(a).all() for a in (means, scales, dc, opacity, quats)):
        raise ValueError(f"{base}: invalid SAM 3D Gaussians")
    paths = {key: str(base.with_suffix(suffix)) for key, suffix in
             (("mesh", ".obj"), ("glb", ".glb"), ("ply", ".ply"), ("asset", ".npz"))}
    mesh.export(paths["mesh"], include_color=False, include_texture=False)
    # glTF requires Y-up. Leave the collision OBJ, PLY and NPZ in world Z-up.
    mesh.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))
    mesh.export(paths["glb"])
    _write_ply(paths["ply"], means, dc, opacity, scales, quats)
    axes = _rotations(quats).astype(np.float32)
    axes *= scales[:, None, :]
    np.savez(paths["asset"], means=means, covariances=axes @ axes.transpose(0, 2, 1),
             colors=np.clip(0.5 + dc / np.sqrt(4 * np.pi), 0, 1), opacities=opacity)
    stats = dict(gaussians=len(means), vertices=len(mesh.vertices), faces=len(mesh.faces),
                 meters_per_sam_unit=float(meters), pose=obs.pose,
                 mask_bounds=obs.bounds.tolist(), surface_depth=obs.surface_depth)
    return dict(**paths, reconstruction=stats)


def reconstruct(job, model=None):
    out = Path(job["out"]).resolve()
    assets = out / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    with Image.open(job["image"]) as source:
        image = np.array(source.convert("RGB"))
    plan = job["plan"]
    objects = {o["id"]: o for o in plan["objects"]}
    source_size = np.array(image.shape[1::-1])
    target_size = np.array([job["width"], job["height"]])
    ratio = min(target_size / source_size)
    pad = (target_size - source_size * ratio) / 2
    frame = np.array([pad, target_size - pad]) - 0.5
    rotation, K = _camera(plan, *target_size)
    foreground = np.zeros(image.shape[:2], dtype=bool)
    background = out / "background.png"
    if model is None:
        model = load_model(job["config"])
    # The notebook API normally recomputes MoGe on each call and returns a
    # downsampled point map. Share the original PyTorch3D camera-space HWC map.
    pipeline = model._pipeline
    with pipeline.device:
        rgba = model.merge_mask_to_rgba(image, np.ones_like(foreground))
        pointmap = pipeline.compute_pointmap(rgba)["pointmap"].permute(1, 2, 0).contiguous()
    depth = _array(pointmap[..., 2])
    observations = {}
    scene_objects = []
    with TemporaryDirectory(dir=out) as stage:
        for index, (name, obj) in enumerate(objects.items()):
            if not obj["reconstruct"]:
                continue
            print(f"SAM 3D Objects: {name}", flush=True)
            mask = _mask(job["masks"][name], tuple(source_size))
            foreground |= mask
            output = model(image, mask, seed=job["seed"], pointmap=pointmap)
            observations[name] = _observe(obj, output, mask, depth, rotation, ratio, pad,
                                          Path(stage) / f"{index}.npz")
            del output
        del pointmap, pipeline, model
        _background(job, image, foreground, ratio, pad, background)
        positions, sizes, scales, view, calibration = _register(
            objects, observations, rotation, K, frame)
        for index, (name, obj) in enumerate(objects.items()):
            item = dict(obj, position=positions[name].tolist(), size=sizes[name].tolist(),
                        asset=None, mesh=None, ply=None, glb=None)
            if name in observations:
                item.update(_export(observations[name], scales[name], assets / f"object_{index:03d}"))
            scene_objects.append(item)

    scene = dict(width=job["width"], height=job["height"], fps=job["fps"], frames=job["frames"],
                 motion=plan["motion"], constraints=plan["constraints"],
                 fov_y=plan["fov_y"], camera_pitch=plan["camera_pitch"],
                 view=view.tolist(), K=K.tolist(), camera_position=(-rotation.T @ view[:3, 3]).tolist(),
                 meters_per_sam_unit=calibration, background=str(background), objects=scene_objects)
    (out / "scene.json").write_text(
        json.dumps(scene, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    reconstruct(json.load(sys.stdin))
