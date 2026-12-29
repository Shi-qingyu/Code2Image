"""Isolated CPU rigid or GPU MPM draft worker."""

import json
import os
import sys
from pathlib import Path

from ..runtime import write_json


def genesis_video(job, plate, out):
    from ..genesis_render import _Scene, _tensor, _video
    from ..sam3d_backend import configure_cuda

    configure_cuda()
    scene = job["scene"]
    draw = set(job["plan"]["draw"])
    visible = [o for o in scene["objects"] if o["id"] in draw]
    render = _Scene(dict(job, scene=dict(scene, objects=visible)), out)
    with _video(
        out, job["ffmpeg"], render.width, render.height, scene["fps"]
    ) as stream:
        for i in range(scene["frames"]):
            if i < job["prefix"]:
                rgb = plate.original(i)
            else:
                render.background = _tensor(plate.frame(i)) / 255
                rgb = render.draw(i, *render.world(i), None)
            stream.write(rgb.tobytes())
    (out / "reference.mp4").replace(out / "draft.mp4")
    return {
        "engine": "Genesis + gsplat",
        "reference_check": {"skipped": "MPM or scheduled events"},
    }


def main():
    job = json.load(sys.stdin)
    os.environ["IMAGEIO_FFMPEG_EXE"] = job["ffmpeg"]
    source, case, out = (Path(job[k]) for k in ("source", "case", "out"))
    if job["preset"]:
        from ..focused_presets import run_preset

        run_preset(job["preset"], source, case, out)
        return
    from ..focused_plate import FocusedPlate

    scene = job["scene"]
    plate = FocusedPlate(source, job["plan"]["remove"], scene["width"], scene["height"],
                         anchored=job["anchored"])
    if len(plate) != scene["frames"] + (job["start"] if job["engine"] == "mujoco" else 0):
        raise ValueError("Mismatched frame count in source plate")
    if job["engine"] == "transport":
        from .focused_transport_render import run

        metrics = run(job, plate, out)
    elif job["engine"] == "genesis":
        metrics = genesis_video(job, plate, out)
    else:
        from .focused_rigid import run

        metrics = run(job, plate, out)
    write_json(out / "metrics.json", dict(metrics, plate=plate.metrics))


if __name__ == "__main__":
    main()
