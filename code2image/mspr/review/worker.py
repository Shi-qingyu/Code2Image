"""Run the normal SAM workers with recording at the predictor boundary."""

import json
from pathlib import Path
import shutil
import sys

from ...runtime import write_json
from ...video_edit.cache import read
from .sam import wrap_reconstructor, wrap_segment


def _associate_calls(stage, scene):
    """Join the actual SAM 3D call sequence to the registered keyframes and object IDs."""
    selected = {0: []}
    for obj in scene["objects"]:
        if obj.get("asset"):
            selected.setdefault(obj["keyframe"], []).append(obj)
    expected = []
    for frame, objects in sorted(selected.items()):
        expected.append(("compute_pointmap", frame, None))
        expected.extend(("reconstruct", frame, obj["id"]) for obj in objects)
    calls = sorted((stage / "calls").iterdir())
    if [read(slot / "status.json")["operation"] for slot in calls] != [s[0] for s in expected]:
        raise ValueError("SAM 3D call sequence does not match the registered objects")
    for slot, (_, frame, obj_id) in zip(calls, expected, strict=True):
        request = slot / "input/request.json"
        write_json(request, dict(read(request), frame_index=frame, object_id=obj_id))


def _segment(job, root, work):
    import torch
    from ...video_edit import tracking

    stage = root / "02_sam3"
    inputs, outputs = stage / "input", stage / "output"
    inputs.mkdir(parents=True)
    outputs.mkdir()
    write_json(inputs / "inventory.json", job["inventory"])
    write_json(inputs / "settings.json", dict(model=Path(job["model"]).name, seed=job["seed"]))
    shutil.copyfile(work / "frames.json", inputs / "frames.json")
    torch.set_num_threads(2)
    torch.manual_seed(job["seed"])
    with torch.inference_mode():
        segment = wrap_segment(tracking._SAM3(tracking.load_model(job)), root)
        tracks = tracking.track([Path(p) for p in job["frames"]], job["inventory"], work, segment)
    write_json(work / "tracks.json", tracks)
    write_json(outputs / "tracks.json", tracks)
    if (work / "masks").exists():
        shutil.copytree(work / "masks", outputs / "masks")


def _reconstruct(job, root, work):
    from ...video_edit import assets

    stage = root / "03_sam3d"
    inputs = stage / "input"
    inputs.mkdir(parents=True)
    for name in ("scene_plan.json", "inventory.json", "tracks.json", "frames.json"):
        shutil.copyfile(work / name, inputs / name)
    write_json(inputs / "settings.json", dict(config=Path(job["config"]).name,
                                             width=job["width"], seed=job["seed"]))
    model = wrap_reconstructor(assets.load_model(job["config"]), root)
    assets.reconstruct(job, model=model)
    _associate_calls(stage, read(work / "scene_assets.json"))


def run(job):
    stage = job["stage"]
    function = {"sam3": _segment, "sam3d": _reconstruct}[stage]
    function(job, Path(job["model_io"]), Path(job["out"]))


if __name__ == "__main__":
    run(json.load(sys.stdin))
