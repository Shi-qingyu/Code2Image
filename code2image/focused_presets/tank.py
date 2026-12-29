"""A dry glass tank, fixed collision walls and a free SAM 3D toy car."""

from pathlib import Path

import cv2
import mujoco as mj
import numpy as np

from .common import FPS, FRAMES, SIZE, positive, source_frame, writer

SUB = 480
DT = 1 / (FPS * SUB)
INITIAL_VELOCITY = [-0.013, 0.0, 0.0]


def toy_cloud(path: Path):
    with np.load(path, allow_pickle=False) as asset:
        keep = asset["opacities"].reshape(-1) > 0.25
        pts = asset["means"][keep].astype(float)
        rgb = asset["colors"][keep][:, ::-1].copy() * 255
    if (
        pts.shape != (len(pts), 3)
        or rgb.shape != pts.shape
        or not np.isfinite(pts).all()
        or not np.isfinite(rgb).all()
    ):
        raise ValueError(f"Invalid SAM 3D car cloud in {path}")
    # Level the reconstructed vehicle against the four estimated wheel contacts.
    feet = []
    for x in (-1, 1):
        for y in (-1, 1):
            wheel = pts[(pts[:, 0] * x > 0.011) & (pts[:, 1] * y > 0.008)]
            if not len(wheel):
                raise ValueError("Incompatible toy car scale or missing wheel geometry")
            feet.append(wheel[wheel[:, 2].argmin()])
    feet = np.asarray(feet)
    slope = np.linalg.lstsq(np.c_[feet[:, :2], np.ones(4)], feet[:, 2], rcond=None)[0]
    up = np.r_[-slope[:2], 1.0]
    up /= np.linalg.norm(up)
    axis = np.cross(up, [0, 1, 0])
    axis /= -np.linalg.norm(axis)
    rotation = np.stack([axis, np.cross(up, axis), up])
    pts = pts @ rotation.T
    # Use extreme support vertices of the SAM3D car for a low-poly collision hull.
    i = np.arange(100)
    Z = 2 * (i + 0.5) / len(i) - 1
    r = np.sqrt(1 - Z * Z)
    normals = np.array([r * np.cos(i * 2.4), r * np.sin(i * 2.4), Z]).T
    # Reduce peak memory by evaluating support directions in small groups.
    support = np.concatenate(
        [(pts @ directions.T).argmax(0) for directions in np.split(normals, 10)]
    )
    hull = pts[np.unique(support)]
    return pts, rgb, rotation, hull


def solve(hull, mass, out):
    vertices = " ".join(f"{x:.8f}" for x in hull.ravel())
    xml = f'''<mujoco>
     <option timestep="{DT}" gravity="0 0 -9.81" integrator="implicitfast" iterations="80" tolerance="1e-10"/>
     <default><geom friction="0.45 0.0005 0.0001" solref=".00045 .71" solimp=".97 .999 .0002"/></default>
     <asset><mesh name="car_mesh" vertex="{vertices}"/></asset>
     <worldbody>
       <geom name="bottom" type="box" pos="0 .11 -.012" size=".205 .161 .012"/>
       <geom name="left" type="box" pos="-.20 .11 .122" size=".005 .16 .122"/>
       <geom name="right" type="box" pos=".20 .11 .122" size=".005 .16 .122"/>
       <geom name="front" type="box" pos="0 -.047 .122" size=".195 .004 .122"/>
       <geom name="rear" type="box" pos="0 .266 .122" size=".195 .004 .122"/>
       <geom name="rock" type="ellipsoid" pos=".112 .185 .014" size=".03 .024 .016"/>
       <body name="car" pos="0 .021 1.037" euler="0 1 0">
        <freejoint/>
        <geom name="toy" type="mesh" mesh="car_mesh" mass="{mass}"/>
        <geom name="wheelA" type="sphere" pos="-.019 -.015 -.0057" size=".0066" mass="0"/>
        <geom name="wheelB" type="sphere" pos="-.019 .015 -.0057" size=".0066" mass="0"/>
        <geom name="wheelC" type="sphere" pos=".019 -.015 -.0057" size=".0066" mass="0"/>
        <geom name="wheelD" type="sphere" pos=".019 .015 -.0057" size=".0066" mass="0"/>
       </body>
     </worldbody>
    </mujoco>'''
    (out / "scene.xml").write_text(xml)
    model = mj.MjModel.from_xml_string(xml)
    data = mj.MjData(model)
    data.qvel[:3] = INITIAL_VELOCITY
    mj.mj_forward(model, data)
    states = []
    first = None
    worst = 0.0
    contacts = set()
    for t in range((FRAMES - 1) * SUB + 1):
        if t % SUB == 0:
            mj.mj_forward(model, data)
            states.append((data.xpos[1].copy(), data.xmat[1].reshape(3, 3).copy()))
        mj.mj_step(model, data)
        for c in data.contact:
            pair = tuple(sorted(model.geom(j).name for j in c.geom))
            contacts.add(pair)
            if "bottom" in pair:
                if first is None:
                    first = t * DT
                worst = min(worst, c.dist)
    if first is None or not np.isfinite([p for p, _ in states]).all():
        raise RuntimeError(
            "The toy car did not reach the bottom with a finite trajectory"
        )
    np.savez(
        out / "motion.npz",
        position=[p for p, R in states],
        rotation=[R for p, R in states],
    )
    return states, {
        "contacts": sorted(contacts),
        "first_hit_seconds": first,
        "peak_penetration_mm": -1000 * float(worst),
        "final_xyz": states[-1][0].tolist(),
        "last_second_drift_mm": float(
            np.linalg.norm(states[-1][0] - states[-FPS - 1][0]) * 1000
        ),
    }


# Fixed camera fitted to first-frame tank corners and source car size.
s, c = np.sin(0.14), np.cos(0.14)
V = np.array([[1, 0, 0], [0, -s, -c], [0, c, -s]])
eye = np.array([0, -0.871, 0.284])


def project(p):
    xyz = (p - eye) @ V.T
    return xyz[..., :2] * (1600 / xyz[..., 2:]) + [572, 360], xyz[..., 2]


def glass_plate(first_frame):
    # The empty volume reveals the back wall. Extend the lit upper wall across the
    # former waterline. Keep the original lamp, reflected light, stone, base and room.
    plate = first_frame.astype(float)
    Y, X = np.indices(plate.shape[:2])
    upper = cv2.GaussianBlur(plate[178:198].mean(0, keepdims=True), (33, 1), 0)
    lower = cv2.GaussianBlur(plate[398:420].mean(0, keepdims=True), (55, 1), 0)
    t = np.clip((Y - 192) / 230, 0, 1)[..., None]
    wall = (
        upper * (1 - t)
        + lower * t
        + np.random.default_rng(23).normal(0, 1.7, (*X.shape, 1))
    )
    left = np.maximum(194 + (Y - 220) * 0.15, 320 - (Y - 201) * 1.50)
    right = np.minimum(958 - (Y - 220) * 0.135, 861 + (Y - 201) * 1.29)
    w = np.minimum.reduce([X - left, right - X, Y - 194, (420 - Y) * 0.11])
    w = np.clip((w + 7) / 13, 0, 1)[..., None]
    plate = plate * (1 - w) + wall * w
    glass = plate.copy()
    for p, q in [((315, 162), (305, 300)), ((858, 161), (872, 300))]:
        cv2.line(glass, p, q, (52, 56, 53), 2)
    for p, q in [
        ((194, 225), (234, 532)),
        ((960, 225), (934, 527)),
        ((246, 216), (909, 213)),
        ((253, 219), (326, 158)),
        ((913, 215), (862, 157)),
    ]:
        cv2.line(glass, p, q, (245, 248, 247), 2)
    plate = np.uint8(np.clip(plate * 0.70 + glass * 0.30, 0, 255))
    # Preserve only the thin housing seam, not the blue liquid reflection.
    for a, b in [((305, 300), (313, 404)), ((872, 300), (867, 404))]:
        cv2.line(plate, a, b, (32, 38, 35), 1, cv2.LINE_AA)
    return plate


def render(plate, pts, rgb, p, rotation):
    uv, _ = project(p)
    im = plate.copy()
    count = 0
    if -80 < uv[1] < 790:
        # Project the original Gaussian centres as opaque coloured surface samples.
        xy, depth = project(pts @ rotation.T + p)
        x, y = np.rint(xy).astype(int).T
        valid = (x >= 0) & (x < 1280) & (y >= 0) & (y < 720)
        x = x[valid]
        y = y[valid]
        depth = depth[valid]
        k = y * 1280 + x
        surface = np.full(720 * 1280, np.inf)
        np.minimum.at(surface, k, depth)
        use = depth < surface[k] + 0.0016
        kk = k[use]
        pix, idx = np.unique(kk, return_inverse=True)
        count = len(pix)
        if count:
            weights = np.bincount(idx)
            colors = np.column_stack(
                [np.bincount(idx, weights=ch) / weights for ch in rgb[valid][use].T]
            )
            ground, _ = project(np.r_[p[:2], 0])
            shade = np.zeros((720, 1280), np.float32)
            cv2.ellipse(shade, tuple(ground.astype(int)), (57, 13), 0, 0, 360, 0.66, -1)
            shade = cv2.GaussianBlur(shade, (0, 0), 2 + min(0.1, p[2]) * 100)
            im = np.uint8(
                im * (1 - shade[..., None] * np.exp(-max(0, p[2] - 0.012) * 15))
            )
            im.reshape(-1, 3)[pix] = np.clip(colors * 1.05 + 4, 0, 255)
    return cv2.resize(im, SIZE, interpolation=cv2.INTER_AREA), count


def run(source, scene, bodies, out):
    car = next((obj for obj in scene["objects"] if obj["id"] == "car"), None)
    if not car or not car.get("asset") or "car" not in bodies:
        raise ValueError(
            "The dry tank requires a SAM 3D car asset and compiled car body"
        )
    mass = positive(bodies["car"]["mass"], "car mass")
    # A source cache can move between hosts while its scene stores the old path.
    path = Path(car["asset"])
    local = source / "assets" / path.name
    if local.is_file():
        path = local
    elif not path.is_absolute():
        path = source / path
    plate = glass_plate(source_frame(source, 0))
    pts, rgb, rotation, hull = toy_cloud(path)
    states, metrics = solve(hull, mass, out)
    visible = []
    with writer(out / "draft.mp4") as write:
        for p, r in states:
            frame, count = render(plate, pts, rgb, p, r)
            write(frame)
            visible.append(count)
    post_impact = visible[int(metrics["first_hit_seconds"] * FPS) + 1 :]
    if not post_impact or not min(post_impact):
        raise RuntimeError("Toy car visibility lost after impact")
    if metrics["peak_penetration_mm"] >= 1.0 or metrics["last_second_drift_mm"] >= 1.0:
        raise RuntimeError("Toy car failed the bottom penetration or settling check")
    return {
        **metrics,
        "engine": "MuJoCo " + mj.__version__,
        "source_asset": path.name,
        "points": len(pts),
        "hull_vertices": len(hull),
        "dt": DT,
        "substeps": SUB,
        "level_rotation": rotation.tolist(),
        "wheel_proxy": "4 fixed spherical contacts",
        "initial_xyz": states[0][0].tolist(),
        "initial_velocity": INITIAL_VELOCITY,
        "camera_position": eye.tolist(),
        "pitch_rad": 0.14,
        "focal": 1600,
        "principal": [572, 360],
        "assumptions": [
            "Dry glass approximated by edge highlights and transparent interior. Wall illumination interpolated from the source.",
            "Source-frame tank and car proportions manually calibrated. Lamp is behind drop path. No target footage.",
            "Car is the only dynamic body. Fixed bottom, four walls and rock. Mass from existing GPT fit. Manual release pose and small horizontal velocity.",
            "Visibility counts approximate pre-downsampling projected surface pixels.",
        ],
        "first_visible": next(j for j, val in enumerate(visible) if val),
        "post_impact_min_visible_pixels": min(post_impact),
        "projected_pixels": visible,
    }
