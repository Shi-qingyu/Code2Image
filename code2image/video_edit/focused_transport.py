"""Calibrate a driven belt, chute and receiving table in a vertical plane.

The source supplies a silhouette, metric length prior and transport speed. The
payload has three unconstrained planar DOFs throughout the counterfactual.
"""

from pathlib import Path

import numpy as np
from PIL import Image

from .cache import read


def _profile(source, track, belt, support, barrier):
    """Measure the belt direction and change of grade along the far rail."""

    def boxes(key):
        return np.array([r["bbox_px"] for r in track[key]], dtype=float)

    belt_boxes = boxes(belt)
    outer = boxes(support)
    gate = boxes(barrier)[0]
    direction = 1 if np.median(outer[:, [0, 2]]) > np.median(belt_boxes[:, [0, 2]]) else -1
    opening = direction * (gate[0] + gate[2]) / 2
    half = (gate[2] - gate[0]) / 2
    belt_end = np.percentile(np.max(direction * belt_boxes[:, [0, 2]], axis=1), 85)

    # Use the first unobscured view of the support. Feet and framing under
    # the deck do not affect its upper silhouette.
    with Image.open(source / track[support][0]["mask_path"]) as image:
        mask = np.asarray(image.convert("L")) > 0
    columns = np.flatnonzero(mask.any(axis=0))[::direction]
    x = columns * direction
    y = mask[:, columns].argmax(axis=0)
    flat = (x >= opening + half) & (x < belt_end)
    if flat.sum() < 10 or x[-1] - belt_end < 20:
        raise ValueError("Insufficient visible belt and receiving surface")
    slope, bias = np.polyfit(x[flat], y[flat], 1)
    # A raised side rail can begin just beyond the segmented belt. Search
    # for its leading lip before fitting the slope and runout as two lines.
    near = (x >= belt_end - 0.05 * half) & (x < belt_end + 0.6 * half)
    residual = y[near] - (x[near] * slope + bias)
    lip = belt_end
    if residual.size and residual.min() < -0.06 * half:
        lip = x[near][residual.argmin()]
    segment = (x >= lip) & (x <= x[-1] - 0.1 * (x[-1] - lip))
    u, v = x[segment] - lip, y[segment]
    if len(u) < 20:
        raise ValueError("Insufficient visible ramp")
    fits = []
    for bend in np.linspace(0.18, 0.82, 65) * u[-1]:
        basis = np.column_stack([np.ones_like(u), u, np.maximum(0, u - bend)])
        coef = np.linalg.lstsq(basis, v, rcond=None)[0]
        fits.append((np.mean((v - basis @ coef) ** 2), bend, coef[1], coef[2]))
    error, span, incline, change = min(fits)
    if not (-0.5 < slope < 0.5 and incline > slope + 0.08 and change < -0.08):
        raise ValueError("No descending ramp and level runout found")

    # Translate the far rail to the travel lane. The aperture spans the belt
    # across its width. The elevated lip itself is not part of the floor.
    end = lip - half
    base = np.interp(opening, x, y)
    top = base + slope * (end - opening)
    profile = np.array(
        [[opening, base], [end, top], [end + span, top + incline * span], [x[-1] - half, 0]], float
    )
    if end <= opening or profile[3, 0] <= profile[2, 0]:
        raise ValueError("Invalid conveyor dimensions")
    profile[:, 0] *= direction
    return profile, float(error**0.5)


def _observations(rows, profile):
    """Use only payload observations from the driven, level surface."""
    entry, seam = profile[:2, 0]
    samples = {}
    for r in rows:
        left, top, right, bottom = r["bbox_px"]
        x, y = (left + right) / 2, (top + bottom) / 2
        if 0.38 < (x - entry) / (seam - entry) < 1 and top < y < bottom:
            samples[r["frame_index"]] = [x, y, right - left, bottom - top]
    if len(samples) < 4:
        raise ValueError("Too few clear observations on the moving belt")
    return np.array(sorted(samples)), np.array([samples[k] for k in sorted(samples)])


def _project(H, points):
    p = np.asarray(points)
    uvw = p @ H[:, :2].T + H[:, 2]
    if not np.isfinite(uvw).all() or np.any(uvw[..., 2] <= 1e-6):
        raise ValueError("Transport projection crosses camera plane")
    return uvw[..., :2] / uvw[..., 2:]


def _calibrate(scene, obj, profile, frames, samples):
    # Back-project the belt endpoints at equal elevation. Use the vertical
    # from the fitted camera, and the payload length to resolve metric scale.
    K = np.asarray(scene["source_K"])
    up = np.asarray(scene["view"])[:3, 2]
    rays = np.linalg.solve(K, np.c_[profile[:2], np.ones(2)].T).T
    a, b = rays
    if abs(a @ up) < 1e-6 or (b @ up) * (a @ up) <= 0:
        raise ValueError("Cannot back-project the belt through the camera horizon")
    forward = b - a * (b @ up) / (a @ up)
    forward /= np.linalg.norm(forward)
    length = max(obj.get("size_m") or obj["size"])
    H = K @ np.column_stack([forward, up, b])
    coords = _project(np.linalg.inv(H), samples[:, :2])
    depth = coords @ H[2, :2] + H[2, 2]
    size = np.median(samples[:, 2:] * depth[:, None], axis=0)
    distance = K[0, 0] * length / size[0]
    H[:, 2] *= distance
    coords *= distance
    s, z = coords.T
    i, j = np.triu_indices(len(frames), 1)
    delta = frames[j] - frames[i]
    rates = (s[j] - s[i]) / delta
    speed = np.median(rates[delta >= max(1, np.ptp(frames) / 3)]) * scene["fps"]
    intercept = np.median(s - frames / scene["fps"] * speed)
    height = 2 * np.median(z)
    if not (0 < speed < 10 and 0 < height < 2 * length):
        raise ValueError("Implausible payload speed or height on transport belt")
    run, drop = _project(np.linalg.inv(H), profile[2]) * [1, -1]
    # The last support is horizontal, so resolve its extent at the ramp
    # foot's elevation instead of fitting a second, unconstrained tilt.
    x = profile[3, 0]
    line = H[0] - x * H[2]
    stop = (line[1] * drop - line[2]) / line[0]
    if not (0 < drop < run < stop and stop - run > length / 2):
        raise ValueError("Inconsistent conveyor calibration")
    return H, size, (run, drop, stop), (length, height, speed, intercept)


def _solve(scene, program, ids, geometry, body, start_frame):
    import mujoco as mj

    actor, belt, support = ids
    payload = program["bodies"][actor]
    length, height, speed, intercept = body
    start_time = start_frame / scene["fps"]
    initial = intercept + speed * start_time
    run, drop, stop = geometry
    gravity = program["gravity"][2]
    # Elastic payloads have density but no rigid-body mass. Give the simplified
    # footprint a matching bulk density. The metal slide provides its own
    # contact coefficient, independent of the moving belt's grip.
    mass = payload.get("mass") or payload["density"] * 0.8 * length * 0.6 * length * height
    friction = program["bodies"][support]["friction"]
    grip = max(payload["friction"], program["bodies"][belt]["friction"])
    pitch = np.arctan2(drop, run)
    thick = 0.04 * length
    # Leave a small expansion joint at the top so a motionless high-friction
    # corner cannot double-count the moving belt's contact at the seam.
    gap = 0.01
    back = max(length * 2, -initial + length)
    steps = 32
    dt = 1 / scene["fps"] / steps
    # The sliding joint supplies tangential velocity at a fixed patch. The
    # cargo itself is never prescribed, including at either change of grade.
    xml = f"""<mujoco>
    <compiler angle="radian"/>
    <option gravity="0 0 {gravity}" timestep="{dt}" cone="elliptic"/>
    <default><geom type="box" solref=".004 1" solimp=".96 .99 .001" contype="2" conaffinity="1"
                   friction="{friction} .001 .0001"/></default>
    <worldbody>
        <geom name="ramp" pos="{run * (1 + gap) / 2 - thick * np.sin(pitch)} 0 {-drop * (1 + gap) / 2 - thick * np.cos(pitch)}"
              euler="0 {pitch} 0" size="{np.hypot(run, drop) * (1 - gap) / 2} {length} {thick}"/>
        <geom name="receiver" pos="{(run + stop) / 2} 0 {-drop - thick}" size="{(stop - run) / 2} {length} {thick}"/>
        <geom name="stop" pos="{stop + thick} 0 {-drop + height / 2}" size="{thick} {length} {height / 2}"/>
        <body name="drive">
            <joint name="motor" type="slide" axis="1 0 0"/>
            <geom name="belt" pos="{-back / 2} 0 {-thick}" size="{back / 2} {length} {thick}"
                  mass="{1000 * mass}" friction="{grip} .001 .0001"/>
        </body>
        <body name="payload" pos="{initial} 0 {height / 2}">
            <joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 0 1"/>
            <joint type="hinge" axis="0 1 0" damping="{0.25 * mass * length**2}"/>
            <geom name="payload" size="{0.4 * length} {0.3 * length} {height / 2}" mass="{mass}"
                  contype="1" conaffinity="2" friction="0 .001 .0001"/>
        </body>
    </worldbody></mujoco>"""
    model = mj.MjModel.from_xml_string(xml)
    data = mj.MjData(model)
    data.qvel[1] = speed
    # The returned prefix is an analytic extrapolation for plotting only.
    # The compositor keeps the original frames until the edit takes effect.
    result = [(intercept + speed * i / scene["fps"], height / 2, 0.0) for i in range(start_frame)]
    contacts = {}
    depth = 0.0
    result.append((initial, height / 2, 0.0))
    for step in range((scene["frames"] - 1 - start_frame) * steps):
        data.qpos[0], data.qvel[0] = 0.0, speed
        mj.mj_step(model, data)
        if (step + 1) % steps == 0:
            s, z, tilt = data.qpos[1:]
            result.append((initial + s, height / 2 + z, tilt))
        for contact in data.contact:
            key = next(
                model.geom(int(g)).name for g in contact.geom if model.geom(int(g)).name != "payload"
            )
            contacts.setdefault(key, start_time + step * dt)
            depth = max(depth, -contact.dist)
    if np.any(data.warning.number) or not np.isfinite(result).all() or depth > 0.1 * height:
        raise ValueError("Unstable conveyor simulation")
    return np.asarray(result), {
        "first_contact_s": contacts,
        "contact_time_origin": "clip_start",
        "solver_start_s": start_time,
        "initial_position_m": [float(initial), float(height / 2)],
        "initial_velocity_m_s": [float(speed), 0.0],
        "max_penetration_mm": 1000 * float(depth),
        "grip": float(grip),
        "slide_friction": float(friction),
        "mass_kg": float(mass),
        "substeps": steps,
    }


def calibrate(source, body_id, belt_id, support_id, barrier_id, *, start_frame=0):
    """Validate the support profile and observed motion before selecting a solver."""
    source = Path(source)
    scene = read(source / "initial/scene.json")
    if not 0 <= start_frame < scene["frames"]:
        raise ValueError("Transport start frame outside source clip")
    obj = next(o for o in scene["objects"] if o["id"] == body_id)
    raw = read(source / "tracks.json")
    rows = raw["tracks"]
    track = {}
    for key in (belt_id, support_id, body_id, barrier_id):
        track[key] = sorted(
            (r for r in rows if r["id"] == key and r["status"] == "visible"),
            key=lambda r: r["frame_index"],
        )
        if not track[key]:
            raise ValueError(f"No visible track for {key}")
    profile, error = _profile(source, track, belt_id, support_id, barrier_id)
    frames, samples = _observations(track[body_id], profile)
    H, size, geometry, body = _calibrate(scene, obj, profile, frames, samples)
    if body[3] + body[2] * start_frame / scene["fps"] >= 0:
        raise ValueError("Transport edits must start before the payload reaches the ramp")
    if error > 0.04 * abs(profile[1, 0] - profile[0, 0]):
        raise ValueError("Unreliable ramp profile")
    return {
        "H": H.tolist(),
        "size": size.tolist(),
        "geometry": list(geometry),
        "body": list(body),
        "profile": profile.tolist(),
        "frames": frames.tolist(),
        "error": error,
    }


def simulate(source, body_id, belt_id, support_id, barrier_id, *, start_frame=0, calibration=None):
    """Return full-length projected poses and diagnostics. Caller preserves the prefix."""
    if calibration is None:
        calibration = calibrate(
            source, body_id, belt_id, support_id, barrier_id, start_frame=start_frame
        )
    scene = read(Path(source) / "initial/scene.json")
    program = read(Path(source) / "initial/program.json")
    H, size, profile = (np.asarray(calibration[k]) for k in ("H", "size", "profile"))
    geometry, body = calibration["geometry"], calibration["body"]
    result, metrics = _solve(
        scene, program, (body_id, belt_id, support_id), geometry, body, start_frame
    )
    points = result[:, :2]
    centers = _project(H, points)
    scale = H[2, 2] / (points @ H[2, :2] + H[2, 2])
    # Sprite is already aligned with the flat belt. Project the tilt relative
    # to that orientation, accounting for foreshortening and travel direction.
    tilt = result[:, 2]
    tangent = _project(H, points + 0.01 * np.c_[np.cos(tilt), -np.sin(tilt)]) - centers
    flat = _project(H, points + [0.01, 0]) - centers
    cross = flat[:, 0] * tangent[:, 1] - flat[:, 1] * tangent[:, 0]
    angle = np.degrees(np.arctan2(cross, (tangent * flat).sum(axis=1)))
    poses = [
        {"center_px": c.tolist(), "angle_deg": float(a), "size_px": (size * factor).tolist()}
        for c, a, factor in zip(centers, angle, scale, strict=True)
    ]
    run, drop, stop = geometry
    metrics.update(
        engine="MuJoCo driven conveyor",
        start_frame=start_frame,
        drive_m_s=float(body[2]),
        body_size_m=[float(body[0]), float(body[1])],
        observations=calibration["frames"],
        rail_rms_px=calibration["error"],
        homography=H.tolist(),
        entry_px=profile[0].tolist(),
        seam_px=profile[1].tolist(),
        ramp_end_px=profile[2].tolist(),
        ramp_run_m=float(run),
        ramp_drop_m=float(drop),
        stop_m=float(stop),
    )
    return poses, metrics
