"""Three staged tabletop experiments with the same Genesis solver as the pilot."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ..genesis_program import compile_program
from ..geometry import camera_matrices
from ..scene import Camera
from .draft_geometry import visible_fractions
from .draft_world import COLORS


FIXTURE = Path(__file__).resolve().parents[2] / "examples/draft_complex_motion.npz"
ACTIONS = {
    "domino": "A red rubber ball rolls right into a row of eight upright wooden dominoes, "
              "alternating gold and green, which topple one after another.",
    "occlusion": "A red rubber ball rolls right, disappears behind an upright opaque golden "
                 "wooden panel, emerges, and strikes a stationary blue rubber ball.",
    "tower": "A red wooden slider hits the base of a tower of five stacked wooden blocks. "
             "The gold and green blocks tumble and the blue top block falls.",
}


def tasks():
    for family, action in ACTIONS.items():
        yield dict(id=family, family=family, variant=0, prompt=action +
                   " Locked wide shot of the whole setup on a warm wooden tabletop. "
                   "Realistic materials, soft studio light. No text or cuts.")


def setup(family):
    gold, green = [235, 177, 48], [56, 154, 85]
    objects, instructions = [], []

    def add(name, shape, size, pos, color, mass=None, friction=.55, bounce=0., speed=0.):
        objects.append(dict(id=name, shape=shape, size=size, position=pos, color=color,
                            dynamic=mass is not None))
        extra = "fixed=True" if mass is None else f"mass={mass}"
        if speed:
            extra += f", velocity=[{speed},0,0], angular_velocity=[0,{2*speed/size[0]},0]"
        instructions.append(f"body('{name}', gs.materials.Rigid, {extra}, "
                            f"friction={friction}, restitution={bounce})")

    add("table", "plane", [2.5, 1.45, .01], [0., 0., 0.], COLORS["table"],
        friction=.21 if family == "tower" else .55)
    if family == "domino":
        camera = Camera((.32, -1.52, .71), (0., 0., .08), (0., 0., 1.), 25.)
        tracked = {"ball": "red"}
        add("ball", "sphere", [.128]*3, [-.52, 0., .064], COLORS["ball"], .28, speed=.235)
        for i in range(8):
            add(f"tile{i+1}", "box", [.023, .10, .15], [-.14 + i*.072, 0., .075],
                green if i % 2 else gold, .046)
    elif family == "occlusion":
        camera = Camera((0., -1.52, .56), (0., 0., .083), (0., 0., 1.), 25.)
        tracked = {"ball": "red", "blue": "blue"}
        for name, x, speed in [("ball", -.51, .223), ("blue", .165, 0.)]:
            add(name, "sphere", [.094]*3, [x, 0., .047], COLORS[name], .1, bounce=.84, speed=speed)
        add("panel", "box", [.25, .036, .212], [-.145, -.117, .106], gold)
    elif family == "tower":
        camera = Camera((.44, -1.53, .70), (0., 0., .19), (0., 0., 1.), 26.)
        tracked = {"striker": "red", "cap": "blue"}
        add("striker", "box", [.13, .12, .074], [-.46, 0., .037], COLORS["ball"], .44, friction=.21)
        for i in range(5):
            add("cap" if i == 4 else f"block{i+1}", "box", [.105, .105, .092],
                [.095, 0., .046 + i*.092], COLORS["blue"] if i == 4 else (green if i % 2 else gold),
                .073, friction=.31)
        instructions.append("at(1.0, impulse('striker', [0.84,0,0]))")
    else:
        raise ValueError(f"Unknown complex family {family}")
    scene = SimpleNamespace(width=256, height=144, camera=camera)
    view, k = camera_matrices(scene)
    world = dict(suite="complex", frames=96, fps=24, objects=objects, tracked=tracked,
                 width=scene.width, height=scene.height, view=view.tolist(), K=k.tolist(),
                 camera_position=list(camera.eye))
    world["program"] = compile_program("\n".join(instructions), world)
    return world


def annotate(world):
    """Require the intended cause and effect before accepting a simulated trajectory."""
    objects = {o["id"]: o for o in world["objects"]}
    visible = visible_fractions(world)
    world["visibility"] = {name: x.tolist() for name, x in visible.items()}
    events = []

    def event(name, time):
        if events and time < events[-1]["time"]:
            raise ValueError(f"{world['id']}: unexpected order at {name}")
        events.append(dict(name=name, time=float(time)))

    def contact(a, b):
        for c in world["contacts"]:
            if set(c["pair"]) == {a, b}:
                return c["time"]
        raise ValueError(f"{world['id']}: no contact between {a} and {b}")

    def first(mask, what):
        indices = np.flatnonzero(mask)
        if not len(indices):
            raise ValueError(f"{world['id']}: missing {what}")
        return indices[0] / world["fps"]

    if world["id"] == "occlusion":
        hidden = np.flatnonzero(visible["ball"] == 0)
        if (len(hidden) < 4 or hidden[0] == 0 or hidden[-1] == world["frames"] - 1
                or np.any(np.diff(hidden) != 1)):
            raise ValueError("Need a single full occlusion with visible lead-in and exit")
        event("hidden", hidden[0] / world["fps"])
        event("revealed", (hidden[-1]+1) / world["fps"])
        event("impact", contact("ball", "blue"))
        blue = objects["blue"]
        if blue["positions"][-1][0] - blue["positions"][0][0] < blue["size"][0]:
            raise ValueError("Blue ball never travels a full diameter")
    elif world["id"] == "tower":
        event("impact", contact("striker", "block1"))
        cap = objects["cap"]
        z = np.array(cap["positions"])[:, 2]
        event("cap_fall", first(z < z[0] - cap["size"][2]/2, "cap falling"))
    elif world["id"] == "domino":
        event("impact", contact("ball", "tile1"))
        for i in range(1, 9):
            if i > 1:
                contact(f"tile{i-1}", f"tile{i}")
            upright = np.array(objects[f"tile{i}"]["rotations"])[:, 2, 2]
            name = {1: "first_tip", 8: "last_tip"}.get(i, f"tile{i}_tip")
            event(name, first(upright < np.sqrt(.5), name))
    world["milestones"] = events
