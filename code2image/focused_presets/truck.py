"""Two free cartons on a prescribed carrier fitted to the source video.

The top of the rear bed edge is the carrier origin. The road runs along
+Y, with +Z pointing up. All distances use meters and time uses seconds.
"""

from itertools import product

import cv2
import mujoco as mj
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

from .common import FPS, FRAMES, SIZE, positive, read, source_frame, writer
from .flatbed_plate import clean

SUB = 48
BED = 1.10
# Approximate horizontal center of the rear edge, manually read in 1280px source.
REAR = np.array(
    [
        [0, 290],
        [6, 398],
        [10, 457],
        [13, 494],
        [15, 510],
        [17, 524],
        [19, 542],
        [21, 553],
        [23, 567],
        [26, 590],
        [28, 600],
        [30, 615],
        [32, 624],
        [34, 634],
        [36, 642],
        [38, 651],
        [41, 665],
        [45, 678],
        [50, 694],
        [56, 710],
        [62, 725],
        [72, 746],
        [80, 762],
        [90, 779],
        [95, 789],
    ]
)
# Speed change near each axle crossing. Calibrated by source positions alone.
SPEED = 17.65
DELTAS = [(15, -2.03), (25, 0.31)]


def travel(t):
    y, v = SPEED * t, SPEED
    w = 0.135
    for frame, change in DELTAS:
        tau = t - frame / FPS
        y += change * 0.5 * (tau + w * np.log(2 * np.cosh(tau / w)))
        v += change * 0.5 * (1 + np.tanh(tau / w))
    return y, v


# Approximate heave and pitch of the supporting bed from its rear edge
# and the cab as the axles pass the bump. No carton motion in this table.
CUES = np.array(
    [
        [0, 0, 0],
        [8, 0, 0],
        [11, 0, 0],
        [14, -0.105, 4.8],
        [17, -0.23, 9.6],
        [19, -0.32, 11.3],
        [20, -0.34, 10.4],
        [22, 0.08, 4.6],
        [24, 0.62, -2.6],
        [27, 1.06, -8.1],
        [30, 1.10, -10.2],
        [32, 0.86, -7.8],
        [34, 0.48, -4.0],
        [36, 0.09, -0.6],
        [37, -0.012, 0.5],
        [40, 0.025, 0],
        [44, 0, 0],
        [48, 0, 0],
        [95, 0, 0],
    ]
)
pose = CubicSpline(
    CUES[:, 0] / FPS, np.c_[CUES[:, 1], np.radians(CUES[:, 2])], bc_type="clamped"
)
# Two separate footprints measured at frame 0. The input crate masks overlap.
BOXES = {
    "crate": ([0.97, 1.34], [1.25, 1.0, 0.88]),
    "crate2": ([-0.83, 2.76], [1.26, 0.98, 0.88]),
}


class Camera:
    """Calibrate with the lane vanishing point and initial rear center."""

    def __init__(self, focal):
        self.focal = positive(focal, "source focal length")
        self.center = np.array([639.5, 359.5])
        pitch = np.arctan((self.center[1] - 317.0) / focal)
        yaw = np.arctan((961.0 - self.center[0]) * np.cos(pitch) / focal)
        self.rotation = Rotation.from_euler("x", pitch).as_matrix() @ np.array(
            [
                [np.cos(yaw), np.sin(yaw), 0.0],
                [0.0, 0.0, -1.0],
                [-np.sin(yaw), np.cos(yaw), 0.0],
            ]
        )
        self.translation = (
            np.r_[(np.array([290.0, 460.0]) - self.center) / focal, 1.0] * 21.65
            - self.rotation[:, 2] * BED
        )
        self.eye = -self.rotation.T @ self.translation

    def project(self, xyz):
        p = np.asarray(xyz) @ self.rotation.T + self.translation
        return self.center + self.focal * p[..., :2] / p[..., 2:]


def solve(params):
    box_xml = ""
    pairs = ""
    for k, (xy, size) in BOXES.items():
        mu = positive(params[k]["friction"], f"{k} friction", allow_zero=True)
        mass = positive(params[k]["mass"], f"{k} mass")
        half = " ".join(str(x / 2) for x in size)
        box_xml += f"""<body name="{k}" pos="{xy[0]} {xy[1]} {BED + size[2] / 2 + 0.0001}">
        <freejoint/><geom type="box" name="{k}" size="{half}" mass="{mass}" friction="{mu} 0.002 0.0001"/></body>"""
        # Explicit contact pairs prevent max(deck_mu, carton_mu) from masking the edit.
        for static in ("deck", "ground", "headboard", "speedbump"):
            pairs += f'<pair geom1="{k}" geom2="{static}" condim="3" friction="{mu} {mu} .002 .0001 .0001" solref=".003 0.72" solimp=".96 .99 .001"/>'
    xml = f"""<mujoco>
    <option gravity="0 0 -9.81" cone="elliptic" timestep="{1 / (FPS * SUB)}" iterations="60"/>
    <default><geom solref=".003 .72" solimp=".96 .99 .001" condim="3"/></default>
    <worldbody>
    <geom name="ground" type="plane" size="10 100 .01" contype="2" conaffinity="1"/>
    <geom name="speedbump" type="box" pos="0 15.2 .08" size="4 .35 .08" contype="2" conaffinity="1"/>
    <body name="carrier" pos="0 0 {BED}"><freejoint/>
        <geom type="box" name="deck" pos="0 2 -.09" size="1.62 2 .09" mass="3000" contype="2" conaffinity="1"/>
        <geom type="box" name="headboard" pos="0 4.08 .65" size="1.62 .08 .65" mass="400" contype="2" conaffinity="1"/>
    </body>
    {box_xml}
    </worldbody><contact>{pairs}</contact></mujoco>"""
    model = mj.MjModel.from_xml_string(xml)
    d = mj.MjData(model)
    d.qvel[7::6] = travel(0)[1]
    result = []
    contacts = {}
    worst = 0.0
    for tick in range((FRAMES - 1) * SUB + 1):
        t = tick * model.opt.timestep
        y, v = travel(t)
        h, a = pose(t)
        vz, w = pose(t, nu=1)
        # Give the driver its actual linear and angular velocities for slip.
        d.qpos[:7] = [0.0, y, BED + h, np.cos(a / 2), np.sin(a / 2), 0.0, 0.0]
        d.qvel[:6] = [0.0, v, vz, w, 0.0, 0.0]
        mj.mj_step(model, d)
        for c in d.contact:
            k = tuple(sorted(model.geom(int(j)).name for j in c.geom))
            stats = contacts.setdefault(
                "/".join(k),
                {"first_s": round(t, 6), "mu": round(float(c.friction[0]), 4)},
            )
            stats["last_s"] = round(t, 6)
            worst = min(worst, float(c.dist))
        if tick % SUB == 0:
            result.append(
                [np.r_[d.body(k).xpos, d.body(k).xmat] for k in ("carrier", *BOXES)]
            )
    state = np.asarray(result)
    if state.shape != (FRAMES, 3, 12) or not np.isfinite(state).all():
        raise RuntimeError("Invalid cargo trajectory")
    stats = {
        "contacts": contacts,
        "max_penetration_mm": -1000 * worst,
        "box_centers_at_end": state[-1, 1:, :3].tolist(),
        "max_heights": state[:, 1:, 2].max(axis=0).tolist(),
    }
    return state, stats


LIGHT = np.array([0.46, 0.52, 0.72])
CORNERS = np.array(list(product([-1.0, 1.0], repeat=3)))
QUAD = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])
SIZES = np.array([spec[1] for spec in BOXES.values()]) / 2


def geom(q):
    return q[:3], q[3:].reshape(3, 3)


def polygon(im, points, color):
    px = np.round(points * 16).astype("int32")
    cv2.fillConvexPoly(
        im, px, tuple(float(v) for v in np.clip(color, 0, 255)), cv2.LINE_AA, 4
    )


def shadow(camera, im, base, box, half):
    p, r = geom(box)
    q, a = geom(base)
    v = (CORNERS * half) @ r.T + p
    local = (v - q) @ a
    delta = local[:, 2].min()
    # Project onto the supporting plane. Trim the shadow at the boundaries of the deck.
    bed = ((p - q) @ a)[1] > -0.05 and delta > -0.1
    if bed:
        px = local[:, :2] - local[:, 2:] * np.array([0.18, 0.56])
        mask = cv2.convexHull(px.astype("float32"))
        area, clip = cv2.intersectConvexConvex(
            mask, np.array([[-1.62, 0], [1.62, 0], [1.62, 4], [-1.62, 4]], "f")
        )
        if area <= 0:
            return
        xy = camera.project(clip.reshape(-1, 2) @ a[:, :2].T + q)
    else:
        delta = v[:, 2].min()
        xy = camera.project(v - v[:, 2:] * np.array([0.18, 0.56, 1.0]))
    xy = cv2.convexHull(xy.astype("f")).reshape(-1, 2)
    x, y, w, h = cv2.boundingRect(xy)
    x = max(0, x - 12)
    y = max(0, y - 12)
    tile = im[y : y + h + 24, x : x + w + 24]
    if not tile.size:
        return
    m = np.zeros(tile.shape[:2], "uint8")
    cv2.fillConvexPoly(m, np.round(xy - [x, y]).astype(np.int32), 185, cv2.LINE_AA)
    k = cv2.GaussianBlur(m, (17, 17), 1.4 + 3 * max(delta, 0))
    tile[:] = tile * (1.0 - k[..., None] / (255 * (1 + 2 * max(delta, 0))))


def carton(camera, im, box, half, shade):
    p, r = geom(box)
    for i in range(3):
        for sign in (-1, 1):
            n = sign * r[:, i]
            c = p + half[i] * n
            if n @ (camera.eye - c) < 0:
                continue
            idx = [j for j in range(3) if j != i]
            basis = (r[:, idx] * half[idx]).T

            def patch(uv, color, c=c, basis=basis):
                polygon(im, camera.project(c + uv @ basis), color)

            def rect(i1, j1, i2, j2, color):
                patch(np.array([[i1, j1], [i2, j1], [i2, j2], [i1, j2]]), color)

            bright = max(0, n @ LIGHT)
            amb = 0.72 + 0.28 * n[2]
            v = shade * (56 + 17 * amb + 225 * bright**1.6)
            color = np.array([0.76, 0.94, 1.04]) * v
            patch(QUAD, color * 0.79)
            patch(QUAD * 0.975, color)
            for k in range(6):
                f = k / 6
                rect(
                    -0.975,
                    -0.975 + 1.95 * f,
                    0.975,
                    -0.975 + 1.95 * (f + 1 / 6),
                    color * (0.92 + 0.14 * f),
                )
            if i != 0:
                rect(-0.073, -0.99, 0.073, 0.99, color * np.array([1.05, 0.96, 0.90]))
                rect(-0.011, -0.99, 0.011, 0.99, color * 0.67)
            if i == 1:
                rect(-0.94, -0.89, -0.56, -0.62, [83, 78, 60])
                for j in [-0.87, -0.82, -0.72, -0.65]:
                    rect(j, -0.85, j + 0.022, -0.66, [125, 118, 101])
                for j in [0.36, 0.50, 0.64]:
                    rect(j, -0.85, j + 0.088, -0.71, color * 0.67)
            rect(-0.98, 0.96, 0.98, 0.98, color * 1.16)
    x, y, w, h = cv2.boundingRect(
        camera.project((CORNERS * half) @ r.T + p).astype("float32")
    )
    tile = im[max(0, y - 3) : y + h + 3, max(0, x - 3) : x + w + 3]
    if not tile.size:
        return
    tile[:] = cv2.GaussianBlur(tile, (5, 5), 0.92)


def render(camera, plate, state):
    frame = plate.copy()
    for q, half in zip(state[1:], SIZES):
        shadow(camera, frame, state[0], q, half)
    for j in np.argsort(state[1:, :3] @ camera.rotation[2])[::-1]:
        carton(camera, frame, state[j + 1], SIZES[j], (1.03, 0.96)[j])
    return cv2.resize(frame, SIZE, interpolation=cv2.INTER_AREA)


def run(source, scene, bodies, out):
    camera = Camera(scene["source_K"][0][0])
    reference = read(source / "initial" / "program.json")["bodies"]
    if not all(name in reference and name in bodies for name in (*BOXES, "truck")):
        raise ValueError(
            "The flatbed requires a truck and two independent cargo bodies"
        )
    if not any(
        bodies[name]["friction"] < reference[name]["friction"] for name in BOXES
    ):
        raise ValueError("The slippery cargo edit must reduce friction")
    refs = {i: source_frame(source, i) for i in (0, FRAMES - 1)}
    meta = {
        "fps": FPS,
        "ticks_per_frame": SUB,
        "solver": "MuJoCo CPU " + mj.__version__,
        "driver_initial_speed_m_s": SPEED,
        "speed_changes": DELTAS,
        "frame_0_camera_R": camera.rotation.tolist(),
        "camera_translation": camera.translation.tolist(),
        "focal_px": camera.focal,
        "cartons": BOXES,
        "driver_cues_frame_heave_pitch_deg": CUES.tolist(),
        "assumptions": [
            "Truck path and deck pitch estimated from unedited video, unaffected by the crates.",
            "Treat the carton friction as the pair coefficient against the deck and road.",
            "Fixed ground and speed bump are invisible. No engine or suspension dynamics estimated.",
        ],
    }
    ref, meta["reference"] = solve(reference)
    edit, meta["edit"] = solve(bodies)
    if not np.allclose(ref[:, 0], edit[:, 0]):
        raise RuntimeError("The edit changed the prescribed carrier motion")
    if np.linalg.norm(ref[:, 1:, :3] - edit[:, 1:, :3]) <= 0.01:
        raise RuntimeError("The friction edit did not change the cargo trajectory")
    meta["source_rear_edge_observations"] = REAR.tolist()
    meta["rear_edge_rmse_px_at_1280"] = float(
        np.sqrt(
            np.mean((camera.project(ref[REAR[:, 0], 0, :3])[:, 0] - REAR[:, 1]) ** 2)
        )
    )
    meta["reference_check"] = {
        "source_has_box_ground_contact": True,
        "replay_has_box_ground_contact": any(
            "ground" in k for k in meta["reference"]["contacts"]
        ),
    }
    meta["edit_minus_reference_end_longitudinal_m"] = (
        edit[-1, 1:, 1] - ref[-1, 1:, 1]
    ).tolist()
    np.savez_compressed(out / "states.npz", reference=ref, edit=edit)
    with writer(out / "replay.mp4") as replay, writer(out / "draft.mp4") as draft:
        for i in range(FRAMES):
            frame = refs[i] if i in refs else source_frame(source, i)
            plate = clean(i, frame, refs)
            replay(render(camera, plate, ref[i]))
            draft(render(camera, plate, edit[i]))
    return meta
