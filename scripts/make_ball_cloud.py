"""Generate a synthetic camera-space 3DGS fixture for the CPU VLM example."""

import json
from pathlib import Path

import numpy as np

from code2image.appearance import dense_cloud
from code2image.geometry import camera_matrices
from code2image.reconstruction import split_plan


def main():
    root = Path(__file__).resolve().parents[1]
    scene, _, _ = split_plan(json.loads((root / "examples/sam3d_ball.json").read_text()))
    ball = next(obj for obj in scene.objects if obj.id == "basketball")
    cloud = dense_cloud(ball, 1024, np.random.default_rng(7))
    view, _ = camera_matrices(scene)
    # The registration stage recovers metric scale and center from arbitrary model units.
    camera = cloud.transform(np.zeros(3), view[:3, :3])
    path = root / "outputs/synthetic_ball.npz"
    path.parent.mkdir(exist_ok=True)
    np.savez_compressed(path, means=camera.means * 5 + [2, -5, 3.5],
                        covariances=camera.covariances * 25,
                        colors=camera.colors, opacities=camera.opacities)
    print(path)


if __name__ == "__main__":
    main()
