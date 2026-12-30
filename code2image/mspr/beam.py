"""Linear Euler–Bernoulli cantilever in local XZ, SI units.

Each node has transverse displacement and slope. An imposed end displacement uses
a quasi-static ramp and hold. Between load changes the linear modes evolve analytically. Gravity
is absent, so an attached point mass contributes inertia only.
"""

import math
from collections import defaultdict

import numpy as np


def _number(v, name, *, positive=False):
    if (type(v) not in (int, float) or not math.isfinite(v)
            or (v <= 0 if positive else v < 0)):
        raise ValueError(f"Invalid {name}: {v!r}")
    return float(v)


def _vertical(vec, name):
    if (not isinstance(vec, (list, tuple)) or len(vec) != 3
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in vec)
            or vec[0] or vec[1]):
        raise ValueError(f"{name} requires a local Z vector [0, 0, z]")
    return float(vec[2])


def _matrices(n, length, rigidity, line_mass):
    """Standard two-node Hermite element. Eliminate the clamped node."""
    h = length / n
    b, c = 6*h, h*h
    ke = rigidity / h**3 * np.array([
        [12, b, -12, b], [b, 4*c, -b, 2*c],
        [-12, -b, 12, -b], [b, 2*c, -b, 4*c],
    ])
    me = line_mass * h / 420 * np.array([
        [156, 22*h, 54, -13*h], [22*h, 4*c, 13*h, -3*c],
        [54, 13*h, 156, -22*h], [-13*h, -3*c, -22*h, 4*c],
    ])
    K = np.zeros((2*n + 2, 2*n + 2))
    M = np.zeros_like(K)
    for i in range(0, 2*n, 2):
        K[i:i+4, i:i+4] += ke
        M[i:i+4, i:i+4] += me
    return K[2:, 2:], M[2:, 2:]


def _attach_masses(M, attachments, length, flip):
    """Add m Nᵀ N at material coordinates u measured from the left end."""
    n = len(M) // 2
    h = length / n
    total = 0.
    for item in attachments:
        u = _number(item["u"], "u")
        if u > 1:
            raise ValueError("Attached mass coordinate u must be in [0, 1]")
        mass = _number(item["mass"], "mass", positive=True)
        pos = n * (1 - u if flip else u)
        cell = min(int(pos), n - 1)
        s = pos - cell
        # Cubic Hermite interpolation of displacement from [w0, slope0, w1, slope1].
        shape = np.array([(1 + 2*s)*(1 - s)**2, h*s*(1 - s)**2,
                          s*s*(3 - 2*s), h*s*s*(s - 1)])
        if cell == 0:
            shape = shape[2:]  # the first node is clamped and eliminated
        block = slice(max(0, 2*cell - 2), 2*cell + 2)
        M[block, block] += mass * np.outer(shape, shape)
        total += mass
    return total


def _modes(K, M):
    # Solve K p = omega^2 M p with mass-normalized modes and only NumPy.
    W = np.linalg.solve(np.linalg.cholesky(M), np.eye(len(M)))
    values, vec = np.linalg.eigh(W @ K @ W.T)
    if not np.all(values > 0):
        raise ValueError("Beam mass or bending stiffness is ill-conditioned")
    return np.sqrt(values), W.T @ vec


def _advance(x, v, dt, w, zeta, load):
    """Exact damped response of unit modal masses to constant modal forces."""
    offset = load / w**2
    x = x - offset
    decay = zeta * w
    wd = w * math.sqrt(1 - zeta**2)
    c, s = np.cos(wd * dt), dt * np.sinc(wd * dt / np.pi)
    gain = np.exp(-decay * dt)
    return (offset + gain * (x*c + (v + decay*x)*s),
            gain * (v*c - (w*w*x + decay*v)*s))


def _loads(actions, end):
    """Group simultaneous loads and keep times in seconds, independent of fps."""
    masses, forces = defaultdict(float), defaultdict(float)
    held = duration = release = None
    preload = False
    for action in actions:
        if action.get("region", end) != end:
            raise ValueError(f"Beam interventions must act at the free {end}")
        kind = action["type"]
        time = _number(action.get("time", 0), "time")
        if kind == "prescribed_displacement":
            if held is not None or time:
                raise ValueError("Expected one initial prescribed displacement")
            held = _vertical(action["displacement"], "displacement")
            preload = action.get("initial_preload", False)
            if type(preload) is not bool:
                raise ValueError("initial_preload must be a boolean")
            if "duration" in action:
                duration = _number(action["duration"], "duration")
        elif kind == "release":
            if release is not None or "time" not in action:
                raise ValueError("Expected one release with a time")
            release = time
        elif kind == "force":
            force = _vertical(action.get("vector", action.get("force")), "force")
            forces[time] += force
            if "duration" in action:
                forces[time + _number(action["duration"], "duration", positive=True)] -= force
        elif kind == "point_mass":
            masses[time] += _number(action["mass"], "mass", positive=True)
        else:
            raise ValueError(f"Unknown beam intervention {kind!r}")
    if release is not None and held is None:
        raise ValueError("Cannot release without a prescribed displacement")
    if release is None:
        release = duration
    ramp = 0. if preload else (duration or 0.)
    if release is not None and release < ramp:
        raise ValueError("Release precedes the end of the displacement ramp")
    return held, ramp, release, masses, forces


def solve(spec, frames, fps):
    """Return (T x nodes x 7 motion in xyz + xyzw order, JSON diagnostics)."""
    fps = _number(fps, "fps", positive=True)
    p = spec["physical_proxy"]
    if p.get("type") != "elastic_beam":
        raise ValueError("Expected an elastic_beam proxy")
    g, mat = p["geometry"], p["material"]
    n = g["segments"]
    if type(n) is not int or n < 1 or type(frames) is not int or frames < 1:
        raise ValueError("segments and frames must be positive integers")
    length, width, thickness = (
        _number(g[k], k, positive=True) for k in ("length", "width", "thickness")
    )
    young = _number(mat["young_modulus"], "young_modulus", positive=True)
    density = _number(mat["density"], "density", positive=True)
    zeta = _number(mat.get("damping_ratio", 0.02), "damping_ratio")
    if zeta > 1:
        raise ValueError("damping_ratio must be in [0, 1]")
    bc = spec["constraints"]
    ends = ("left_end", "right_end")
    if len(bc) != 1 or bc[0]["type"] != "clamped" or bc[0]["region"] not in ends:
        raise ValueError("Expected one clamped end")
    flip = bc[0]["region"] == "right_end"
    held, ramp, release, masses, forces = _loads(spec.get("intervention", []), ends[0 if flip else 1])
    rigidity = young * width * thickness**3 / 12
    K, M = _matrices(n, length, rigidity, density * width * thickness)
    attachments = defaultdict(list)
    for item in p.get("attached_masses", []):
        attachments[_number(item.get("time", 0), "time")].append(item)
    attached_mass = _attach_masses(M, attachments.pop(0, []), length, flip)
    tip_mass = _number(p.get("tip_mass", 0), "tip_mass") + masses.pop(0, 0)
    M[-2, -2] += tip_mass
    w, P = _modes(K, M)
    frequency = float(w[0] / (2*math.pi))
    # Static displacement under a point load. DOFs alternate displacement and slope.
    u = np.arange(1, n+1) / n
    initial = (held or 0.) * np.column_stack(
        (u*u*(3-u)/2, 1.5*u*(2-u)/length)
    ).ravel()
    x, v = np.zeros_like(w), np.zeros_like(w)
    sample = {i / fps: i for i in range(frames)}
    states = np.zeros((frames, n+1, 2))
    energy = np.empty(frames)
    prev = force = max_gain = 0.
    unforced = True
    times = sample.keys() | masses.keys() | attachments.keys() | forces.keys() | {release or 0.}
    for t in sorted(times):
        if t > (frames-1)/fps:
            break
        prescribed = held is not None and (release is None or t <= release)
        if t > prev:
            unforced &= force == 0. and prev >= ramp
            if not prescribed:
                x, v = _advance(x, v, t-prev, w, zeta, force * P[-2])
        if prescribed:
            amplitude, speed = 1., 0.
            if t < ramp:
                phase = math.pi * t / ramp
                amplitude = .5 * (1 - math.cos(phase))
                speed = .5 * math.pi / ramp * math.sin(phase)
            shape = P.T @ (M @ initial)
            x, v = amplitude * shape, speed * shape
        if t in masses or t in attachments:
            # Evaluate any imposed ramp at t *before* impact. Simultaneous resting
            # loads share a single momentum-preserving update, even between frames.
            disp, momentum = P @ x, M @ (P @ v)
            added_tip = masses.get(t, 0.)
            M[-2, -2] += added_tip
            tip_mass += added_tip
            attached_mass += _attach_masses(M, attachments.get(t, []), length, flip)
            w, P = _modes(K, M)
            x, v = P.T @ (M @ disp), P.T @ momentum
        force += forces.get(t, 0.)
        if t in sample:
            i = sample[t]
            states[i, 1:] = (P @ x).reshape(n, 2)
            energy[i] = .5 * (v @ v + (w*x) @ (w*x))
            if i and unforced:
                max_gain = max(max_gain, float(energy[i] - energy[i-1]))
            unforced = True
        prev = t
    if flip:
        states = states[:, ::-1].copy()
        states[:, :, 1] *= -1
    motion = np.zeros((frames, n+1, 7))
    motion[:, :, 0] = np.linspace(0., length, n+1)
    motion[:, :, 2] = states[:, :, 0]
    # Rotate +X onto [1, 0, dw/dx] using local Y as the bending axis.
    half = -.5 * np.arctan(states[:, :, 1])
    motion[:, :, 4] = np.sin(half)
    motion[:, :, 6] = np.cos(half)
    if not np.isfinite(motion).all() or not np.isfinite(energy).all():
        raise ValueError("Non-finite beam solution")
    stretch = np.linalg.norm(np.diff(motion[:, :, :3], axis=1), axis=2) / (length / n)
    metrics = {
        "model": "linear_euler_bernoulli",
        "first_frequency_hz": frequency,
        "final_first_frequency_hz": float(w[0] / (2*math.pi)),
        "tip_mass_kg": tip_mass,
        "attached_mass_kg": attached_mass,
        "damping_ratio": zeta,
        "release_time_s": release,
        "max_strain": float(np.abs(stretch - 1).max()),
        "max_anchor_drift_m": float(np.abs(states[:, -1 if flip else 0, 0]).max()),
        "peak_displacement_m": float(np.abs(states[:, :, 0]).max()),
        "max_relative_energy_increase": max_gain / float(energy.max()) if energy.max() else 0.,
        "energy_j": energy.tolist(),
        "energy_final_to_peak": float(energy[-1]/energy.max()) if energy.max() else None,
    }
    return motion, metrics
