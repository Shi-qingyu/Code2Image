"""Tabletop rigid-body stimuli. All renderers consume the same recorded poses."""

import json
from pathlib import Path

import numpy as np

from ..genesis_program import compile_program
from ..runtime import run_worker, write_json


FIXTURE = Path(__file__).resolve().parents[2] / "examples/draft_motion.npz"
COLORS = {"table": [183, 142, 95], "ball": [226, 32, 21], "blue": [21, 80, 211]}
ACTIONS = {
    "drop": "A red rubber ball drops vertically and bounces on the table.",
    "collision": "A red rubber ball rolls right and strikes a stationary blue rubber ball.",
    "roll": "A single red rubber ball rolls from left to right.",
    "head_on": "Red and blue rubber balls roll towards each other and collide head-on.",
}


def tasks():
    for variant in range(5):
        for family, action in ACTIONS.items():
            yield dict(id=family if not variant else f"{family}_{variant}", family=family,
                       variant=variant, prompt=action + " Fixed camera, realistic rubber, "
                       "warm wooden tabletop, soft natural studio light. No text or cuts.")


def _setup(task):
    family, variant = task["family"], task["variant"]
    base = "drop" if family == "drop" else "collision"
    with np.load(FIXTURE, allow_pickle=False) as data:
        scene = json.loads(str(data[base]))
    if task["id"] == base:
        return scene, base

    scene.pop("contacts")
    objects = scene["objects"]
    x = scene["camera_position"][0]
    radius = objects[1]["size"][0] / 2
    # Keep the full four-second path inside the common camera, including the
    # receiving ball travelling right after an almost elastic collision.
    speed = 0.085 + variant * 0.004 if family == "roll" else 0.085 - variant * 0.003
    bounce = 0.5 + variant * 0.09
    if family == "drop":
        objects[1]["position"] = [x - 0.16 + 0.066 * variant, 0, 0.14 + 0.024 * variant]
        speed = 0.
    else:
        objects[1]["position"] = [x - 0.19, 0, radius]
        if family == "roll":
            objects.pop()
        else:
            objects[2]["position"] = [x + (0.15 if family == "head_on" else 0.025), 0, radius]

    source = "body('table', gs.materials.Rigid, fixed=True, friction=0.5)\n"
    for obj in objects[1:]:
        velocity = speed if obj["id"] == "ball" else (-speed if family == "head_on" else 0.)
        source += (f"body('{obj['id']}', gs.materials.Rigid, mass=0.06, friction=0.55, "
                   f"restitution={bounce}, velocity=[{velocity},0,0], "
                   f"angular_velocity=[0,{velocity / radius},0])\n")
    scene["program"] = compile_program(source, scene)
    return scene, None


def project(world, obj):
    """Pinhole center in pixel-center coordinates and approximate screen radius."""
    xyz = np.array(obj["positions"])
    view = np.asarray(world["view"])
    camera = xyz @ view[:3, :3].T + view[:3, 3]
    p = camera @ np.asarray(world["K"]).T
    if (p[:, 2] <= obj["size"][0] / 2).any():
        raise ValueError(f"{obj['id']} intersects the camera")
    return p[:, :2] / p[:, 2:], world["K"][0][0] * obj["size"][0] / (2 * p[:, 2])


def build(task, folder, width, python, backend, *, resimulate=False):
    """Materialize a renderer-independent world once per case, before seeding H3."""
    from . import draft_complex

    complex_scene = task["family"] in draft_complex.ACTIONS
    if complex_scene:
        world = draft_complex.setup(task["family"])
        cached = None if resimulate else task["id"]
    else:
        world, cached = _setup(task)
    if cached:
        with np.load(draft_complex.FIXTURE if complex_scene else FIXTURE, allow_pickle=False) as data:
            if complex_scene:
                record = json.loads(str(data[cached]))
                if record["scene"] != world:
                    raise ValueError("Recorded scene changed. Use --resimulate with a fresh output directory")
                world["contacts"] = record["contacts"]
            poses = {k.removeprefix(cached + "_"): data[k] for k in data if k.startswith(cached + "_")}
        source = "recorded-genesis"
    else:
        job = dict(out=folder, scene=world, program=world["program"], seed=42,
                   substeps=16, backend=backend, particle_size=0.01)
        run_worker(python, "genesis_sim", job, "" if backend == "cpu" else None)
        events = json.loads((folder / "events.json").read_text())
        world["contacts"] = events["contacts"]
        frames = []
        for i in range(world["frames"]):
            with np.load(folder / "motion" / f"{i:05d}.npz", allow_pickle=False) as f:
                frames.append(dict(f))
        poses = {k: np.stack([f[k] for f in frames]) for k in frames[0]}
        source = f"genesis-{backend}"

    if task["family"] in ("collision", "head_on") and not any(
            set(c["pair"]) == {"ball", "blue"} for c in world["contacts"]):
        raise ValueError(f"{task['id']}: no ball impact")
    height = width * 9 // 16
    f = world["K"][0][0] * width / world["width"]
    world.update(id=task["id"], source=source, width=width, height=height,
                 K=[[f, 0, (width-1)/2], [0, f, (height-1)/2], [0, 0, 1]])
    for obj in world["objects"]:
        name = obj["id"]
        p, r = poses[name + "__pos"], poses[name + "__rot"]
        if (p.shape != (world["frames"], 3) or r.shape != (world["frames"], 3, 3)
                or not np.isfinite(p).all() or not np.allclose(r @ r.transpose(0, 2, 1), np.eye(3), atol=1e-4)
                or not np.allclose(np.linalg.det(r), 1, atol=1e-4)):
            raise ValueError(f"Invalid trajectory: {name}")
        obj.update(positions=p.tolist(), rotations=r.tolist())
        if not complex_scene:
            obj["color"] = COLORS[name]
        if obj["shape"] == "sphere":
            center, radius = project(world, obj)
            if np.any(np.minimum(center, [width-1, height-1] - center) < radius[:, None]):
                raise ValueError(f"{task['id']}: {name} cropped by camera")
    if complex_scene:
        draft_complex.annotate(world)
    write_json(folder / "world.json", world)
    return world
