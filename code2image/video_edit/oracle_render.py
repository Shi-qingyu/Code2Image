"""M2 diagnostic using simulation truth. Kept out of the prediction command."""

import argparse
import os
from pathlib import Path

from ..runtime import write_json
from . import dataset, oracle, physics
from .cache import Stage, digest, read


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data/PhyCoVE"))
    p.add_argument("--out", type=Path, default=Path("outputs/code2video_editing/pilot"))
    p.add_argument("--case", required=True, help="scene/case_id for a simulation edit")
    p.add_argument("--map", action="append", required=True, metavar="TRACK_ID=GT_ID")
    root = Path(__file__).resolve().parents[2]
    p.add_argument("--sam3d-python", default=os.getenv("SAM3D_PYTHON", root / ".venv-sam3d/bin/python"))
    p.add_argument("--sam3d-device", default=os.getenv("CUDA_VISIBLE_DEVICES", "0").split(",")[0])
    args = p.parse_args(argv)
    mapping = {}
    for spec in args.map:
        key, _, val = spec.partition("=")
        if not key or not val or key in mapping:
            p.error("Provide one distinct --map TRACK_ID=GT_ID for every Gaussian asset")
        mapping[key] = val
    case = dataset.select(args.data, "simulation", [args.case])[0][0]
    run = args.out.expanduser().resolve()
    source = run / "predicted/simulation/sources" / case.scene
    target = run / "oracle_asset/simulation"
    scene = read(source / "scene_assets.json")
    ground = args.data / "scenes" / case.scene / "cases"
    src = ground / "source/ground_truth_transforms.json"
    for name, gt in (("sources/" + case.scene, src),
                     ("cases/" + case.name, ground / case.case_id / "ground_truth_transforms.json")):
        folder = target / name
        stage = Stage(target, folder, "oracle", dict(source=digest(src), trajectory=digest(gt),
                      assets=digest(source / "scene_assets.json")), dict(mapping=mapping),
                      ["scene.json", "assets", "motion", "draft.mp4", "controls"])
        with stage.publish() as out:
            calibrated = oracle.write_motion(scene, src, gt, mapping, out)
            video = physics.render(args, calibrated, physics.visual_program(calibrated), out)
            video.replace(out / "draft.mp4")
            for obj in calibrated["objects"]:
                if obj.get("asset"):
                    obj["asset"] = str(folder / "assets" / Path(obj["asset"]).name)
            write_json(out / "scene.json", calibrated)
        print(folder / "draft.mp4")


if __name__ == "__main__":
    main()
