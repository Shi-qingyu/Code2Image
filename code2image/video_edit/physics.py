"""Validated rigid and MPM programs, solver outputs and draft rendering."""

import json
from pathlib import Path

import imageio_ffmpeg
import numpy as np

from .. import genesis_program, runtime
from ..bench.phycove_media import check_clip
from .cache import read

_CLASSES = {name: cls for cls, name in genesis_program.MATERIALS.items()}


def _literal(value):
    return json.dumps(value, allow_nan=False, separators=(",", ":"))


def serialize_program(program):
    """Write normalized body and action data back into the compiler's literal DSL."""
    lines = [f"gravity({_literal(program['gravity'])})"]
    for name, body in program["bodies"].items():
        material = body["material"]
        solver = "static" if body["fixed"] else "rigid" if material == "rigid" else "mpm"
        if material not in _CLASSES or solver != body["solver"] or (body["fixed"] and material != "rigid"):
            raise ValueError(f"{name}: inconsistent solver and material")
        fields = [f"fixed={body['fixed']}"]
        for field in (*genesis_program.ACTIVE_FIELDS[material], "velocity", "angular_velocity"):
            if body.get(field) is not None:
                fields.append(f"{field}={_literal(body[field])}")
        lines.append(f"body({_literal(name)}, {_CLASSES[material]}, {', '.join(fields)})")
    for event in program["events"]:
        action = event["action"]
        if action not in ("release", "hold", "velocity", "impulse", "force", "torque"):
            raise ValueError(f"Unsupported action {action}")
        values = [event["target"]]
        if action not in ("hold", "release"):
            values.append(event["vector"])
        if event["duration"]:
            values.append(event["duration"])
        call = f"{action}({', '.join(map(_literal, values))})"
        if event["contact"]:
            args = ", ".join(map(_literal, event["contact"]))
            lines.append(f"on_contact({args}, {call})")
        else:
            lines.append(f"at({_literal(event['time'])}, {call})")
    return "\n".join(lines) + "\n"


def validated_program(scene, folder):
    program = genesis_program.compile_program((folder / "physics.phys").read_text("utf-8"), scene)
    if program != read(folder / "program.json"):
        raise ValueError("Published program.json does not match physics.phys")
    return program


def visual_program(scene):
    return {"bodies": {obj["id"]: {"solver": "rigid" if obj["dynamic"] else "static"}
                       for obj in scene["objects"]}}


def check_motion(scene, folder, interventions=(), *, program=None):
    """Require the actual solver's state and stable particle identities through removal."""
    counts = {}
    removed = {e["object_id"]: e["frame_index"] for e in interventions if e["op"] == "remove"}
    for i in range(scene["frames"]):
        with np.load(folder / f"motion/{i:05d}.npz", allow_pickle=False) as frame:
            for obj in scene["objects"]:
                name = obj["id"]
                present = bool(frame.get(name + "__present", True))
                if present != (i < removed.get(name, scene["frames"])):
                    raise ValueError(f"{name}: wrong presence at frame {i}")
                if not present:
                    if name + "__particles" in frame:
                        raise ValueError(f"{name}: removed particles at frame {i}")
                    continue
                mpm = (program["bodies"][name]["solver"] == "mpm" if program is not None
                       else name + "__particles" in frame)
                if mpm:
                    p, F = frame[name + "__particles"], frame[name + "__F"]
                    if (p.ndim != 2 or p.shape[1] != 3 or not len(p)
                            or len(p) != counts.setdefault(name, len(p))
                            or F.shape != (len(p), 3, 3) or not np.isfinite(p).all()
                            or not np.isfinite(F).all()):
                        raise ValueError(f"{name}: invalid particle state at frame {i}")
                else:
                    p, r = frame[name + "__pos"], frame[name + "__rot"]
                    if (p.shape != (3,) or r.shape != (3, 3) or not np.isfinite(p).all()
                            or not np.allclose(r.T @ r, np.eye(3), atol=1e-4) or np.linalg.det(r) < 0):
                        raise ValueError(f"{name}: invalid rigid transform at frame {i}")


def simulate(args, scene, program, folder, interventions=()):
    if genesis_program.compile_program(serialize_program(program), scene) != program:
        raise ValueError("Unvalidated physics program")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    job = dict(scene=scene, program=program, out=folder, interventions=list(interventions),
               seed=args.seed, backend=args.backend, substeps=args.substeps,
               particle_size=args.particle_size, grid_density=args.grid_density,
               mpm_bounds=args.mpm_bounds, video_edit=True)
    runtime.run_worker(args.genesis_python, "genesis_sim", job,
                       args.genesis_device if args.backend == "gpu" else "")
    events = read(folder / "events.json")
    if events.get("interventions", []) != list(interventions):
        raise ValueError("Genesis did not apply the requested interventions")
    check_motion(scene, folder, interventions, program=program)
    return events


def render(args, scene, program, folder, *, controls=True, motion=None):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if scene.get("asset_mode") in ("primitive", "compound"):
        from . import primitive_render
        if controls:
            raise ValueError("Primitive rendering produces RGB drafts only")
        path = primitive_render.render(scene, program, folder, Path(motion or folder / "motion"),
                                       particle_size=getattr(args, "particle_size", None))
        check_clip(path)
        return path
    job = dict(out=folder, scene=scene, program=program, controls=controls,
               motion=motion or folder / "motion", save_gaussians=False, neighbors=8,
               ffmpeg=imageio_ffmpeg.get_ffmpeg_exe())
    runtime.run_worker(args.sam3d_python, "genesis_render", job, args.sam3d_device)
    path = folder / "reference.mp4"
    check_clip(path)
    if controls:
        for i in range(scene["frames"]):
            if not (folder / f"controls/{i:05d}.npz").is_file():
                raise ValueError(f"Missing controls for frame {i}")
    return path
