"""Export SAM 3D Objects assets and render matched views in its CUDA environment."""

import json
import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from . import sam3d_backend


def _camera(pose, center, distance, azimuth, elevation):
    """Orbit the centered object relative to the predicted input orientation."""
    from pytorch3d.transforms import euler_angles_to_matrix

    angles = pose.new_tensor([azimuth, elevation, 0]).deg2rad()
    rotation = pose @ euler_angles_to_matrix(angles, "YXZ")
    translation = pose.new_tensor([0, 0, distance]) - center @ rotation
    # PyTorch3D uses row vectors, +x left, +y up. gsplat uses OpenCV columns.
    view = torch.eye(4, device=pose.device)
    view[:3, :3] = rotation.T
    view[:3, 3] = translation
    view[:2] *= -1
    return rotation, translation, view


def _clay(mesh, rotation, translation, fov, size, background):
    """Show surface detail with fixed camera-space lighting, independent of texture."""
    from pytorch3d.ops import interpolate_face_attributes
    from pytorch3d.renderer import FoVPerspectiveCameras, MeshRasterizer, RasterizationSettings

    camera = FoVPerspectiveCameras(device=rotation.device, R=rotation[None],
                                  T=translation[None], fov=fov, znear=0.001)
    settings = RasterizationSettings(image_size=2 * size, faces_per_pixel=1,
                                     blur_radius=0.0, perspective_correct=True)
    fragments = MeshRasterizer(cameras=camera, raster_settings=settings)(mesh)
    normals = mesh.verts_normals_packed() @ rotation
    normal = interpolate_face_attributes(fragments.pix_to_face, fragments.bary_coords,
                                         normals[mesh.faces_packed()])[0, :, :, 0]
    normal = F.normalize(normal, dim=-1)
    # Show the visible side even for open, thin surfaces.
    normal = torch.where(normal[..., 2:] > 0, -normal, normal)
    key = (normal @ normal.new_tensor([0.42, 0.63, -0.65])).clamp_min(0)
    rim = (1 + normal[..., 2]).clamp(0, 1).pow(3)
    clay = normal.new_tensor([0.79, 0.85, 0.92])
    lit = clay * (0.32 + 0.72 * key + 0.16 * rim)[..., None]
    rgb = torch.where(fragments.pix_to_face[0] >= 0, lit, background)
    return rgb.reshape(size, 2, size, 2, 3).mean(dim=(1, 3))


def _save(rgb, path):
    pixels = rgb.clamp(0, 1).mul(255).round().byte().cpu().numpy()
    Image.fromarray(pixels).save(path)


@torch.no_grad()
def _render(output, folder, angles, size, background):
    from gsplat import rasterization
    from pytorch3d.structures import Meshes
    from pytorch3d.transforms import quaternion_to_matrix

    # The raw mesh shares the Gaussian frame. The GLB exporter separately rotates to Y-up.
    raw = output["mesh"][0]
    verts = raw.vertices.float()
    mesh = Meshes(verts=[verts], faces=[raw.faces.long()])
    center = (verts.amin(0) + verts.amax(0)) / 2
    radius = (verts - center).norm(dim=1).max().item()
    fov = 35.0
    distance = 1.12 * radius / math.sin(math.radians(fov / 2))
    focal = size / (2 * math.tan(math.radians(fov / 2)))
    K = verts.new_tensor([[focal, 0, size / 2], [0, focal, size / 2], [0, 0, 1]])
    pose = quaternion_to_matrix(output["rotation"].float().reshape(4))
    bg = verts.new_tensor(background) / 255
    gs = output["gs"]
    params = dict(means=gs.get_xyz.float().contiguous(),
                  quats=gs.get_rotation.float().contiguous(),
                  scales=gs.get_scaling.float().contiguous(),
                  opacities=gs.get_opacity.flatten().float().contiguous(),
                  colors=gs.get_features.float().contiguous(), sh_degree=0)
    views = []
    for index, (azimuth, elevation) in enumerate(angles):
        R, T, view = _camera(pose, center, distance, azimuth, elevation)
        # In packed mode this gsplat version drops the camera dimension when
        # checking backgrounds. Composite its premultiplied RGB over the same
        # background as the mesh using the remaining transmittance.
        image, alpha, _ = rasterization(**params, viewmats=view[None], Ks=K[None],
                                       width=size, height=size, packed=True)
        gs_name, mesh_name = f"gs_{index:02d}.png", f"mesh_{index:02d}.png"
        _save(image[0] + (1 - alpha[0]) * bg, folder / gs_name)
        _save(_clay(mesh, R, T, fov, size, bg), folder / mesh_name)
        views.append(dict(azimuth=azimuth, elevation=elevation, gs=gs_name, mesh=mesh_name,
                          local_to_opencv=view.tolist()))
    return dict(size=size, K=K.tolist(), views=views, gaussians=len(params["means"]),
                vertices=len(verts), triangles=len(raw.faces))


def _reconstruct(model, folder, seed, job):
    with Image.open(folder / "input.png") as source:
        mask = sam3d_backend._mask(folder / "mask.png", source.size)
        image = np.array(source.convert("RGB"))
    output = model(image, mask, seed=seed)
    if not output["mesh"][0].success:
        raise RuntimeError(f"{folder}: SAM 3D produced an empty mesh")
    output["gs"].save_ply(str(folder / "gaussians.ply"))
    output["glb"].export(str(folder / "mesh.glb"))
    pose = sam3d_backend._export(output, folder / "gaussians.npz")
    info = _render(output, folder, job["angles"], job["size"], job["background"])
    info.update(seed=seed, pose=pose, pose_convention="PyTorch3D local to camera, wxyz, rows",
                frames={"ply": "SAM 3D local", "glb": "local (x, z, -y)",
                        "npz": "local origin, OpenCV camera axes, model units"})
    (folder / "reconstruction.json").write_text(json.dumps(info, indent=2) + "\n")


def main():
    job = json.load(sys.stdin)
    model = sam3d_backend.load_model(job["config"])
    for item in job["items"]:
        print(f"SAM 3D + gsplat: {item['folder']}", flush=True)
        _reconstruct(model, Path(item["folder"]), item["seed"], job)


if __name__ == "__main__":
    main()
