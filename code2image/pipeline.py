"""One rigid-body simulation, multiple renderings and a model-independent handoff."""

from contextlib import ExitStack
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .appearance import Cloud, dense_cloud, sparse_cloud, world_arrays
from .dynamic_gaussians import save_dynamic
from .experiment import disk_mask, rgb_difference, spin_control
from .geometry import backdrop, camera_matrices, spheres
from .mesh import MeshRenderer
from .physics import simulate
from .ply import load_ply
from .splat import render_splats
from .video import Comparison, video_writer

MODES = ("gray", "sparse", "translation", "mesh", "hybrid")


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def _save_state(out, scene, tr, view, K):
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / "trajectory.npz", ids=[o.id for o in scene.objects],
        times=np.arange(scene.frames) / scene.fps, view=view, K=K,
        positions=tr.positions, rotations=tr.rotations, velocities=tr.velocities,
        angular_velocities=tr.angular_velocities,
    )
    write_json(out / "contacts.json", tr.contacts)


def prepare_clouds(scene, modes, samples, assets):
    if samples < 32:
        raise ValueError("samples must be at least 32")
    unknown = assets.keys() - {o.id for o in scene.objects}
    if unknown:
        raise ValueError(f"unknown asset object ids: {sorted(unknown)}")
    if not {"hybrid", "translation"}.intersection(modes):
        if assets:
            raise ValueError("assets require hybrid or translation mode")
        return []
    clouds = []
    for i, obj in enumerate(scene.objects):
        if obj.id in assets:
            path = Path(assets[obj.id])
            clouds.append(load_ply(path) if path.suffix.lower() == ".ply" else Cloud.load(path))
        else:
            rng = np.random.default_rng([scene.seed, i])
            clouds.append(dense_cloud(obj, samples, rng))
    return clouds


def run(scene, out, *, modes=("hybrid",), samples=4096, assets=None, compare_spin=None,
        program=None, clouds=None):
    if not modes or set(modes) - set(MODES) or len(set(modes)) != len(modes):
        raise ValueError(f"choose distinct modes from {MODES}")
    if compare_spin and program is not None:
        raise ValueError("--compare-spin uses an uncontrolled trajectory and cannot take --program")
    assets = assets or {}
    out = Path(out)
    view, K = camera_matrices(scene)
    bg = backdrop(scene)
    dense = prepare_clouds(scene, modes, samples, assets) if clouds is None else clouds
    sparse = [sparse_cloud(obj) for obj in scene.objects]
    trajectory = simulate(scene, program=program)
    runs = {out: trajectory}
    if compare_spin:
        idx, control, delta = spin_control(scene, trajectory, compare_spin)
        runs[out / "no_spin"] = control
        comparison = Comparison(scene, modes)
        errors = {mode: [] for mode in modes}

    manifest = {
        "stage": "draft", "prompt": scene.prompt, "seed": scene.seed,
        "width": scene.width, "height": scene.height, "fps": scene.fps, "frames": scene.frames,
        "physical_gaussians": {o.id: len(o.gaussians) for o in scene.objects},
        "appearance_gaussians": {o.id: len(c.means) for o, c in zip(scene.objects, dense)},
        "samples": samples, "assets": {k: str(v) for k, v in assets.items()},
        "videos": {mode: f"{mode}.mp4" for mode in modes},
    }
    for folder, tr in runs.items():
        _save_state(folder, scene, tr, view, K)
    if program is not None:
        (out / "program.py").write_text(program.source, encoding="utf-8")
        write_json(out / "program.events.json", trajectory.events)
        manifest.update(program="program.py", events="program.events.json")
        if "hybrid" in modes:
            save_dynamic(out / "dynamic_gaussians.npz", scene, dense, trajectory)
            manifest["dynamic_gaussians"] = "dynamic_gaussians.npz"
    write_json(out / "scene.json", asdict(scene))
    with ExitStack() as stack:
        meshes = {m: stack.enter_context(MeshRenderer(scene, view, K, m == "mesh"))
                  for m in modes if m in ("gray", "mesh")}
        writers = {(folder, m): stack.enter_context(video_writer(
            folder / f"{m}.mp4", scene.width, scene.height, scene.fps))
            for folder in runs for m in modes}
        if compare_spin:
            compare_writer = stack.enter_context(video_writer(
                out / "comparison.mp4", comparison.width, comparison.height, scene.fps))

        for t in range(scene.frames):
            rows = {mode: [] for mode in modes}
            for folder, tr in runs.items():
                pos, rot = tr.positions[t], tr.rotations[t]
                for mode in modes:
                    if mode in meshes:
                        frame = meshes[mode].render(pos, rot, bg)
                    else:
                        clouds = sparse if mode == "sparse" else dense
                        q = tr.rotations[0] if mode == "translation" else rot
                        arrays = world_arrays(clouds, pos, q, spheres(scene, pos, q))
                        frame = render_splats(*arrays, view, K, bg)
                    writers[folder, mode](frame)
                    rows[mode].append(frame)
            if compare_spin:
                mask = disk_mask(scene, view, K, trajectory.positions[t, idx],
                                 scene.objects[idx].gaussians[0].scale[0])
                for mode, pair in rows.items():
                    errors[mode].append(rgb_difference(pair, mask))
                preview = comparison.compose(rows, t / scene.fps)
                compare_writer(preview)
                if t == scene.frames // 4:
                    Image.fromarray(preview).save(out / "comparison.png")
            if (t + 1) % 12 == 0 or t + 1 == scene.frames:
                print(f"Rendered {t + 1}/{scene.frames}", flush=True)
    if compare_spin:
        manifest["spin_test"] = {
            "object": compare_spin, "max_center_error_m": delta,
            "control": "no_spin", "comparison": "comparison.mp4",
            "mean_rgb_mae": {m: float(np.mean(values)) for m, values in errors.items()},
        }
        write_json(out / "spin_mae.json", errors)
    write_json(out / "manifest.json", manifest)
    return manifest
