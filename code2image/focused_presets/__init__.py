"""Calibrated CPU drafts for two source clips with local rigid-body edits.

The source frames and the saved SAM 3D / GPT scene are inputs. These presets
do not load an edited target, previously rendered draft or target trajectory.
Importing this module does not require the physics worker's dependencies.
"""

from pathlib import Path
from tempfile import TemporaryDirectory

from ..runtime import write_json
from .common import FPS, FRAMES, read

TRUCK = "flatbed_speed_bump/edit_slippery_cargo"
TANK = "fish_tank_toy/edit_delete_water"
SUPPORTED_PRESETS = frozenset({TRUCK, TANK})


def run_preset(preset: str, source: Path, case: Path, out: Path) -> dict:
    """Apply a calibrated preset to a prepared source and compiled edit.

    Publish a 640x360 silent draft, diagnostics and metrics in a separate
    directory. All camera, mask and motion cues use the 1280x720 originals.
    """
    if preset not in SUPPORTED_PRESETS:
        raise ValueError(f"Unsupported focused preset {preset!r}")
    source, case, out = map(Path, (source, case, out))
    if out.resolve() in (source.resolve(), case.resolve()):
        raise ValueError("Preset output must be separate from the input folders")
    scene = read(case / "scene.json")
    if (scene.get("frames"), scene.get("fps"), scene.get("source_size")) != (
        FRAMES,
        FPS,
        [1280, 720],
    ):
        raise ValueError(
            f"{preset} requires 96 frames at 24 fps from a 1280x720 source"
        )
    edits = read(case / "patch.json")["edits"]
    bodies = read(case / "program.json")["bodies"]
    if preset == TANK:
        if (
            edits != [{"op": "remove", "object_id": "water", "frame_index": 0}]
            or "water" in bodies
        ):
            raise ValueError("The dry tank requires water removal at frame 0")
        from .tank import run
    else:
        if not edits or not all(
            edit.get("op") in ("set", "scale")
            and edit.get("property") == "friction"
            and edit.get("object_id") in {"crate", "crate2"}
            and edit.get("frame_index") == 0
            for edit in edits
        ):
            raise ValueError("The flatbed requires a cargo friction edit at frame 0")
        from .truck import run

    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)
        metrics = run(source, scene, bodies, stage)
        metrics.update(preset=preset, frames=FRAMES, fps=FPS)
        write_json(stage / "metrics.json", metrics)
        # Keep an interrupted run from leaving a partial draft for refinement.
        for path in sorted(stage.iterdir(), key=lambda p: p.name == "draft.mp4"):
            path.replace(out / path.name)
    return metrics
