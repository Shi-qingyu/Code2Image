"""CPU rigid solver and RGB-D compositing for SAM 3D assets, in SI units."""

from contextlib import closing
from itertools import combinations, product
from pathlib import Path
from xml.etree import ElementTree as ET

import cv2
import imageio_ffmpeg
import mujoco as mj
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from .cache import read
from .primitives import open_vessel


def cloud(obj):
    """Use reliable SAM 3D samples for both geometry and colors in local coordinates."""
    with np.load(obj["asset"], allow_pickle=False) as samples:
        ids = np.flatnonzero(samples["opacities"].reshape(-1) > 0.25)
        if len(ids) < 4:
            raise ValueError(f"{obj['id']}: no usable SAM 3D surface")
        ids = ids[:: max(1, int(np.ceil(len(ids) / 120000)))]
        xyz = samples["means"][ids] * np.asarray(
            obj.get("asset_scale", [1] * 3), np.float32
        )
        rgb = np.rint(255 * samples["colors"][ids].clip(0, 1)).astype(np.uint8)
    return xyz, rgb


def _numbers(x):
    return " ".join(f"{n:.10g}" for n in np.ravel(x))


def _quat(rotation):
    return _numbers(np.roll(Rotation.from_matrix(rotation).as_quat(), 1))


def _hull(points):
    """Extreme points of the colored surface in approximately uniform directions."""
    i = np.arange(96)
    z = 2 * (i + 0.5) / len(i) - 1
    r = np.sqrt(1 - z * z)
    directions = np.r_[
        np.c_[r * np.cos(i * 2.4), r * np.sin(i * 2.4), z], np.eye(3), -np.eye(3)
    ]
    indices = np.unique((points @ directions.T.astype(np.float32)).argmax(0))
    return points[indices]


def _shapes(obj, assets, clouds):
    name, kind = obj["id"], obj["shape"]
    size = np.asarray(obj["size"])
    if kind == "plane":
        return [{"type": "plane", "size": "0 0 .01"}]
    if obj.get("cavity"):
        shape = "cylinder" if obj["cavity"]["section"] == "round" else "box"
        parts, _ = open_vessel(shape, size, [1] * 3)
        return [
            {
                "type": p["shape"],
                "size": _dimensions(p["shape"], np.array(p["size"])),
                "pos": _numbers(p["offset"]),
                "quat": _quat(p["rotation"]),
            }
            for p in parts
        ]
    if kind == "mesh":
        key = (obj["asset"], tuple(obj.get("asset_scale", [])))
        if key not in clouds:
            clouds[key] = cloud(obj)
        points = _hull(clouds[key][0])
        if np.linalg.matrix_rank(points - points.mean(0)) == 3:
            ET.SubElement(assets, "mesh", name=name, vertex=_numbers(points))
            return [{"type": "mesh", "mesh": name}]
        kind = "box"
    return [{"type": kind, "size": _dimensions(kind, size)}]


def _dimensions(shape, size):
    half = size / 2
    if shape == "sphere":
        return _numbers([np.median(half)])
    if shape in ("cylinder", "capsule"):
        radius = min(half[:2])
        return _numbers(
            [radius, max(0.00001, half[2] - (radius if shape == "capsule" else 0))]
        )
    if shape not in ("box", "ellipsoid"):
        raise ValueError(f"Unsupported rigid shape {shape}")
    return _numbers(half)


def _damping(restitution):
    # Damping ratio of an underdamped impact oscillator. MuJoCo's soft
    # constraints approximate this response, especially at coarse timesteps.
    loss = -np.log(np.clip(restitution, 1e-4, 0.9999))
    return max(0.05, loss / np.hypot(np.pi, loss))


def _model(scene, program, clouds, edit_fields, steps, path):
    doc = ET.Element("mujoco")
    dt = 1 / (scene["fps"] * steps)
    ET.SubElement(
        doc,
        "option",
        gravity=_numbers(program["gravity"]),
        timestep=str(dt),
        cone="elliptic",
    )
    assets = ET.SubElement(doc, "asset")
    world = ET.SubElement(doc, "worldbody")
    contacts = ET.SubElement(doc, "contact")
    geoms = {}
    bodies = program["bodies"]
    for obj in scene["objects"]:
        name = obj["id"]
        params = bodies[name]
        body = ET.SubElement(
            world,
            "body",
            name=name,
            pos=_numbers(obj["position"]),
            quat=_quat(obj.get("rotation", np.eye(3))),
        )
        if not params["fixed"]:
            ET.SubElement(body, "freejoint", name=name)
        parts = _shapes(obj, assets, clouds)
        geoms[name] = []
        for j, part in enumerate(parts):
            geom = f"{name}__{j}"
            geoms[name].append(geom)
            if not params["fixed"]:
                part["mass"] = str(params["mass"] / len(parts))
            # Only explicitly paired contacts are enabled. No contacts inside a shell.
            ET.SubElement(body, "geom", name=geom, contype="0", conaffinity="0", **part)
    pairs = []
    for a, b in combinations(geoms, 2):
        if bodies[a]["fixed"] and bodies[b]["fixed"]:
            continue

        def coefficient(field, pair=(a, b)):
            owners = [n for n in pair if (n, field) in edit_fields] or pair
            return max(bodies[k][field] for k in owners)

        mu = coefficient("friction")
        restitution = coefficient("restitution")
        damping = _damping(restitution)
        # MuJoCo's positive-format stiffness grows as 1/(timeconst*damping)^2.
        # Bound the natural frequency even for almost elastic collisions.
        time_constant = max(2.1 * dt / damping, 0.002)
        pairs.append({"pair": [a, b], "friction": mu, "restitution": restitution})
        for first, second in product(geoms[a], geoms[b]):
            ET.SubElement(
                contacts,
                "pair",
                geom1=first,
                geom2=second,
                condim="3",
                friction=f"{mu} {mu} .001 .0001 .0001",
                solref=f"{time_constant} {damping}",
                solimp=".96 .99 .001",
            )
    ET.indent(doc)
    ET.ElementTree(doc).write(path, encoding="utf-8")
    return mj.MjModel.from_xml_path(str(path)), pairs


def solve(scene, program, clouds, fields, steps, path):
    model, pairs = _model(scene, program, clouds, fields, steps, path)
    data = mj.MjData(model)
    for name, b in program["bodies"].items():
        if not b["fixed"]:
            joint = data.joint(name)
            joint.qvel[:3] = b["velocity"]
            # MuJoCo free-joint angular velocity uses body coordinates.
            joint.qvel[3:] = (
                Rotation.from_quat(np.roll(joint.qpos[3:], -1))
                .inv()
                .apply(b["angular_velocity"])
            )
    states = {name: [] for name in program["bodies"]}
    hits = {}
    worst = 0.0
    for tick in range((scene["frames"] - 1) * steps + 1):
        # mj_step leaves xpos and xmat at the beginning of this substep.
        mj.mj_step(model, data)
        if tick % steps == 0:
            for name, seq in states.items():
                body = data.body(name)
                seq.append(np.r_[body.xpos, body.xmat])
        for c in data.contact:
            pair = sorted(model.body(model.geom_bodyid[g]).name for g in c.geom)
            key = "/".join(pair)
            hits.setdefault(
                key, {"first_s": tick * model.opt.timestep, "mu": float(c.friction[0])}
            )
            worst = min(worst, float(c.dist))
    poses = {k: np.asarray(seq) for k, seq in states.items()}
    if np.any(data.warning.number) or not all(
        np.isfinite(q).all() for q in poses.values()
    ):
        raise ValueError(f"Unstable local solve for {path.name}: {data.warning.number}")
    return poses, {
        "contact_parameters": pairs,
        "contacts": hits,
        "max_penetration_mm": -1000 * worst,
    }


def _reprojection(source, scene, poses):
    projection = np.asarray(scene["source_K"]) @ np.array(scene["view"])[:3]
    errors = {o["id"]: [] for o in scene["objects"] if o["dynamic"]}
    for row in read(source / "tracks.json")["tracks"]:
        k = row["id"]
        if row["status"] == "visible" and k in errors:
            xy = projection @ np.r_[poses[k][row["frame_index"], :3], 1.0]
            if xy[2] > 0:
                errors[k].append(np.linalg.norm(xy[:2] / xy[2] - row["center_px"]))
    return {k: float(np.median(v)) if v else None for k, v in errors.items()}


def _splat(frame, depth, pose, points, rgb, view, K):
    rotation = view[:3, :3] @ pose[3:].reshape(3, 3)
    translation = view[:3, :3] @ pose[:3] + view[:3, 3]
    coords = points @ rotation.T.astype("f") + translation.astype("f")
    z = coords[:, 2]
    h, w = depth.shape
    uv = coords @ K.T
    ok = (
        (z > 0.01)
        & (uv[:, 0] >= 0)
        & (uv[:, 1] >= 0)
        & (uv[:, 0] < w * z)
        & (uv[:, 1] < h * z)
    )
    ids = np.flatnonzero(ok)
    if not len(ids):
        return
    x, y = (uv[ids, :2] / z[ids, None]).astype(int).T
    flat = y * w + x
    np.minimum.at(depth.ravel(), flat, z[ids])
    front = z[ids] == depth.ravel()[flat]
    frame.reshape(-1, 3)[flat[front]] = rgb[ids[front]]


def _contact_shadow(frame, pose, points, plane_z, view, K):
    """A short ambient shadow on a known support, attenuated as the body lifts."""
    xyz = points[::32] @ pose[3:].reshape(3, 3).T + pose[:3]
    bottom = xyz[:, 2].min()
    height = max(0.001, xyz[:, 2].max() - bottom)
    lift = max(0.0, bottom - plane_z) / height
    if lift >= 0.4:
        return
    foot = xyz[xyz[:, 2] < bottom + 0.25 * height]
    foot[:, 2] = plane_z
    uv = (foot @ view[:3, :3].T + view[:3, 3]) @ K.T
    if len(uv) < 3 or uv[:, 2].min() <= 0.01:
        return
    hull = cv2.convexHull((uv[:, :2] / uv[:, 2:]).astype("f")).reshape(-1, 2)
    lo = np.maximum(0, np.floor(hull.min(0)).astype(int) - 12)
    hi = np.minimum(frame.shape[1::-1], np.ceil(hull.max(0)).astype(int) + 13)
    if (hi <= lo).any():
        return
    tile = frame[lo[1] : hi[1], lo[0] : hi[0]]
    mask = np.zeros(tile.shape[:2], np.uint8)
    cv2.fillConvexPoly(mask, np.rint(hull - lo).astype(np.int32), 100, cv2.LINE_AA)
    alpha = cv2.GaussianBlur(mask, (19, 19), 4.0)[..., None] * ((1 - 2.5 * lift) / 255)
    tile[:] = tile * (1 - alpha)


def _video(job, plate, out, poses, clouds):
    scene = job["scene"]
    w, h = scene["width"], scene["height"]
    view, K = np.asarray(scene["view"]), np.array(scene["K"], dtype="f")
    scale = 2 if w <= 768 else 1
    K[:2] *= scale
    K[:2, 2] += 0.5
    source = Path(job["source"])
    visible = {}
    planes = {
        o["id"]: o["position"][2] for o in scene["objects"] if o["shape"] == "plane"
    }
    supports = {
        o["id"]: planes[o["resting_on"]]
        for o in scene["objects"]
        if o.get("resting_on") in planes
    }
    occluders = {}
    for o in scene["objects"]:
        k = o["id"]
        if k in job["plan"]["draw"]:
            key = (o["asset"], tuple(o.get("asset_scale", [])))
            if key not in clouds:
                clouds[key] = cloud(o)
            visible[k] = clouds[key]
        elif o["shape"] != "plane" and not o.get("hollow"):
            occluders[k] = float(view[2, :3] @ o["position"] + view[2, 3])
    writer = imageio_ffmpeg.write_frames(
        out / "draft.mp4",
        (w, h),
        fps=scene["fps"],
        macro_block_size=1,
        codec="libx264",
        quality=8,
        output_params=["-threads", "2", "-movflags", "+faststart"],
    )
    counts = []
    with closing(writer):
        next(writer)
        for i in range(len(plate)):
            if i < job["start"]:
                counts.append(None)
                writer.send(plate.original(i).tobytes())
                continue
            step = i - job["start"]
            image = plate.frame(i)
            if scale > 1:
                image = np.repeat(np.repeat(image, scale, 0), scale, 1)
            depth = np.full(image.shape[:2], np.inf, "f")
            for k, z in occluders.items():
                mask = source / "masks" / k / f"{i:05d}.png"
                if z > 0 and mask.is_file():
                    with Image.open(mask) as m:
                        area = (
                            np.asarray(m.convert("L").resize((w * scale, h * scale)))
                            > 127
                        )
                    depth[area] = np.minimum(depth[area], z)
            background = depth.copy()
            for k, (points, _) in visible.items():
                if k in supports:
                    _contact_shadow(image, poses[k][step], points, supports[k], view, K)
            for k, (points, rgb) in visible.items():
                _splat(image, depth, poses[k][step], points, rgb, view, K)
            visible_area = depth < background
            # Reduce point noise only within the projected surfaces. Restore
            # single pixel holes without blurring any retained background.
            if visible_area.any():
                mask = cv2.morphologyEx(
                    visible_area.astype(np.uint8),
                    cv2.MORPH_CLOSE,
                    np.ones((3, 3), np.uint8),
                ).astype(bool)
                mask &= visible_area | np.isinf(background)
                image[mask] = cv2.medianBlur(image, 3)[mask]
            if scale > 1:
                image = np.asarray(Image.fromarray(image).reduce(scale))
                visible_area = visible_area.reshape(h, scale, w, scale).any(axis=(1, 3))
            counts.append(int(visible_area.sum()))
            writer.send(image.tobytes())
    return counts


def run(job, plate, out):
    cv2.setNumThreads(2)
    scene = job["scene"]
    source = Path(job["source"])
    fields = {(c["object_id"], c["property"]) for c in job["changes"]}
    clouds = {}
    steps = max(48, job["substeps"])
    metrics = {"engine": f"MuJoCo {mj.__version__}", "substeps": steps,
               "motion_start_frame": job["start"]}
    original = job["original"]
    if original["events"] or any(
        b["solver"] == "mpm" for b in original["bodies"].values()
    ):
        metrics["reference_check"] = {
            "skipped": "source needs non-rigid solver or scheduled events"
        }
    else:
        ref, check = solve(
            job["reference"], original, clouds, fields, steps, out / "reference.xml"
        )
        check["median_center_error_source_px"] = _reprojection(
            source, job["reference"], ref
        )
        metrics["reference_check"] = check
        np.savez_compressed(out / "reference.npz", **ref)
    poses, metrics["edit"] = solve(
        scene, job["program"], clouds, fields, steps, out / "scene.xml"
    )
    np.savez_compressed(out / "motion.npz", **poses)
    metrics["projected_pixels"] = _video(job, plate, out, poses, clouds)
    return metrics
