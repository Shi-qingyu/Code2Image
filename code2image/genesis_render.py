"""Stream Genesis motion through object-local Gaussian assets in the gsplat environment."""

from contextlib import contextmanager
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
import torch


_NEAR = 0.01


def _tensor(data):
    return torch.as_tensor(data, dtype=torch.float32, device="cuda")


class _Skin:
    """Bind splats to material particles once, retaining their original identities."""

    def __init__(self, centers, particles, gradients, neighbors):
        from scipy.spatial import cKDTree

        if not len(particles) or neighbors < 1:
            raise ValueError("MPM skinning requires particles and at least one neighbor")
        k = min(neighbors, len(particles))
        self.rest = _tensor(particles)
        self.inverse = torch.linalg.inv(_tensor(gradients))
        self.indices = torch.empty((len(centers), k), dtype=torch.long, device=self.rest.device)
        self.weights = torch.empty_like(self.indices, dtype=torch.float32)
        # Bound the temporary neighborhood tensor even for million-splat assets.
        self.chunk = max(1, 524288 // k)
        tree = cKDTree(particles)
        for part in self._chunks():
            d, indices = tree.query(centers[part], k=np.arange(1, k + 1), workers=4)
            w = 1 / np.maximum(d, 1e-8) ** 2
            self.indices[part] = torch.as_tensor(indices, device=self.rest.device)
            self.weights[part] = _tensor(w / w.sum(axis=1, keepdims=True))

    def _chunks(self):
        for start in range(0, len(self.indices), self.chunk):
            yield slice(start, start + self.chunk)

    def deform(self, particles, gradients, centers, covariances, dst, dst_cov):
        # Particle i carries x to p_i(t) + F_i(t) F_i(0)^-1 (x - p_i(0)).
        # Blend the 3x4 affine maps, preserving particle-relative offsets even
        # for Gaussians on the surface outside the sampled particle volume.
        linear = gradients @ self.inverse
        shift = particles - (linear @ self.rest[..., None]).squeeze(-1)
        maps = torch.cat((linear, shift[..., None]), dim=-1).flatten(1)
        for part in self._chunks():
            affine = torch.bmm(self.weights[part, None], maps[self.indices[part]])
            affine = affine.reshape(-1, 3, 4)
            A = affine[:, :, :3]
            dst[part] = (A @ centers[part, :, None]).squeeze(-1) + affine[:, :, 3]
            dst_cov[part] = A @ covariances[part] @ A.mT
            # Preserve a positive variance under a locally collapsed deformation.
            dst_cov[part].diagonal(dim1=-2, dim2=-1).add_(1e-12)


class _Body:
    def __init__(self, obj, solver, asset, initial, neighbors):
        self.name = obj["id"]
        self.solver = solver
        centers = asset["means"]
        cov = asset["covariances"]
        if "asset_scale" in obj:
            scale = np.asarray(obj["asset_scale"], dtype=np.float32)
            centers = centers * scale
            cov = cov * scale[:, None] * scale[None, :]
        if solver != "rigid":
            rotation = np.asarray(obj.get("rotation", np.eye(3)), dtype=np.float32)
            centers = centers @ rotation.T + np.asarray(obj["position"])
            cov = rotation @ cov @ rotation.T
        self.centers = _tensor(centers)
        self.cov = _tensor(cov)
        if solver == "mpm":
            self.skin = _Skin(centers, initial[self.name + "__particles"],
                              initial[self.name + "__F"], neighbors)
        elif solver not in ("rigid", "static"):
            raise ValueError(f"{self.name}: unknown solver {solver}")

    def place(self, motion, means, cov):
        if self.solver == "rigid":
            R = _tensor(motion[self.name + "__rot"])
            means[:] = self.centers @ R.T + _tensor(motion[self.name + "__pos"])
            cov[:] = R @ self.cov @ R.T
        elif self.solver == "mpm":
            self.skin.deform(_tensor(motion[self.name + "__particles"]),
                             _tensor(motion[self.name + "__F"]),
                             self.centers, self.cov, means, cov)
        else:
            means[:] = self.centers
            cov[:] = self.cov


class _Scene:
    def __init__(self, job, out):
        scene = job["scene"]
        self.view, self.K = _tensor(scene["view"]), _tensor(scene["K"])
        self.projection = self.K @ self.view[:3]
        self.width, self.height = scene["width"], scene["height"]
        with Image.open(scene["background"]) as bg:
            bg = bg.convert("RGB").resize((self.width, self.height), Image.Resampling.LANCZOS)
            self.background = _tensor(np.array(bg)) / 255
        self.motion = Path(job.get("motion", out / "motion"))
        self.bodies = []
        colors, opacities = [], []
        with np.load(self.motion / "00000.npz", allow_pickle=False) as initial:
            for obj in scene["objects"]:
                if not obj.get("asset"):
                    continue  # invisible collision proxy
                body = job["program"]["bodies"][obj["id"]]
                solver = body["solver"]
                # Do not blend disjoint clumps or spray back together after separation.
                neighbors = 1 if body.get("material") in ("liquid", "sand") else job["neighbors"]
                with np.load(obj["asset"], allow_pickle=False) as asset:
                    self.bodies.append(_Body(obj, solver, asset, initial, neighbors))
                    colors.append(asset["colors"])
                    opacities.append(asset["opacities"])
        self.ids = [b.name for b in self.bodies]
        self.offsets = np.cumsum([0] + [len(b.centers) for b in self.bodies])
        self.ranges = [slice(a, b) for a, b in zip(self.offsets, self.offsets[1:])]
        self.opacity = _tensor(np.concatenate(opacities) if opacities else []).flatten()
        self.controls = out / "controls" if job["controls"] else None
        self.gaussians = out / "gaussians" if job["save_gaussians"] else None
        # Render RGB, displacement, correspondence weight and per-object indicators
        # together so every control sees exactly the same ordering and occlusion.
        channels = 6 + len(self.ids) if self.controls else 3
        self.features = self.opacity.new_zeros((len(self.opacity), channels))
        if colors:
            self.features[:, :3] = _tensor(np.concatenate(colors))
        if self.controls:
            self.controls.mkdir(exist_ok=True)
            for i, part in enumerate(self.ranges):
                self.features[part, 6 + i] = 1
        if self.gaussians:
            self.gaussians.mkdir(exist_ok=True)
            np.savez(self.gaussians / "attributes.npz", ids=self.ids, offsets=self.offsets,
                     colors=self.features[:, :3].cpu().numpy(), opacities=self.opacity.cpu().numpy(),
                     fps=scene["fps"], frames=scene["frames"], K=scene["K"], view=scene["view"])

    def world(self, frame):
        means = self.opacity.new_empty((len(self.opacity), 3))
        cov = self.opacity.new_empty((len(self.opacity), 3, 3))
        present = []
        with np.load(self.motion / f"{frame:05d}.npz", allow_pickle=False) as motion:
            for body, part in zip(self.bodies, self.ranges):
                present.append(bool(motion.get(body.name + "__present", True)))
                if present[-1]:
                    body.place(motion, means[part], cov[part])
                else:
                    means[part] = 0
                    cov[part] = 0
        return means, cov, present

    def _flow(self, means, following):
        """Source-visible forward motion of Gaussian centers in pixels."""
        if following is None:
            self.features[:, 3:6] = 0
            return
        P = self.projection
        current = means @ P[:, :3].T + P[:, 3]
        target = following @ P[:, :3].T + P[:, 3]
        valid = (current[:, 2:] > _NEAR) & (target[:, 2:] > _NEAR)
        uv = current[:, :2] / current[:, 2:].clamp_min(_NEAR)
        uv_next = target[:, :2] / target[:, 2:].clamp_min(_NEAR)
        self.features[:, 3:5] = torch.where(valid, uv_next - uv, 0.0)
        self.features[:, 5:6] = valid

    def _save_controls(self, name, pixels, alpha):
        # gsplat returns premultiplied feature sums. Depth in RGB+ED mode
        # is already normalized. Keep the mask channels premultiplied.
        weight = pixels[..., 5]
        flow = pixels[..., 3:5] / weight[..., None].clamp_min(1e-8)
        valid = (weight > 1e-3) & (weight >= 0.5 * alpha)
        for axis, length in enumerate((self.width, self.height)):
            centers = torch.arange(length, device=flow.device) + 0.5
            endpoint = flow[..., axis] + (centers if axis == 0 else centers[:, None])
            valid &= (endpoint >= 0) & (endpoint < length)
        np.savez_compressed(self.controls / name, ids=self.ids,
                            alpha=alpha.cpu().numpy(), depth=pixels[..., -1].cpu().numpy(),
                            masks=pixels[..., 6:-1].movedim(-1, 0).cpu().numpy(),
                            flow=flow.cpu().numpy(), flow_valid=valid.cpu().numpy())

    def draw(self, frame, means, cov, present, following):
        name = f"{frame:05d}.npz"
        if self.gaussians:
            np.savez(self.gaussians / name, means=means.cpu().numpy(),
                     covariances=cov.cpu().numpy(), present=present)
        # Keep stable mask channel IDs, even if all objects have been removed.
        if not any(present):
            if self.controls:
                image = means.new_zeros((self.height, self.width, 7 + len(self.ids)))
                self._save_controls(name, image, image[..., 0])
            return self.background.mul(255).round().byte().cpu().numpy()
        from gsplat import rasterization

        if self.controls:
            self._flow(means, following[0] if following else None)
            if following:
                for exists, part in zip(following[2], self.ranges):
                    if not exists:
                        self.features[part, 3:6] = 0
        keep = slice(None)
        if not all(present):
            keep = torch.as_tensor(np.repeat(present, np.diff(self.offsets)), device=means.device)
        pixels, alpha, _ = rasterization(
            means=means[keep], covars=cov[keep], quats=None, scales=None, opacities=self.opacity[keep],
            colors=self.features[keep], viewmats=self.view[None], Ks=self.K[None],
            width=self.width, height=self.height, near_plane=_NEAR, packed=True,
            render_mode="RGB+ED" if self.controls else "RGB",
        )
        if self.controls:
            self._save_controls(name, pixels[0], alpha[0, ..., 0])
        rgb = pixels[0, ..., :3] + (1 - alpha[0]) * self.background
        return rgb.clamp(0, 1).mul(255).round().byte().cpu().numpy()


@contextmanager
def _video(out, ffmpeg, width, height, fps):
    # The SAM 3D environment only needs the ffmpeg binary from the launcher.
    with TemporaryDirectory(dir=out) as tmp:
        path = Path(tmp) / "reference.mp4"
        command = [ffmpeg, "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                   "-s", f"{width}x{height}", "-r", str(fps), "-i", "-", "-an",
                   "-c:v", "libx264", "-threads", "2", "-preset", "fast", "-crf", "15",
                   "-pix_fmt", "yuv444p" if width % 2 or height % 2 else "yuv420p",
                   "-movflags", "+faststart", str(path)]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
            yield proc.stdin
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError(f"ffmpeg failed with exit code {proc.returncode}")
        path.replace(out / path.name)


@torch.no_grad()
def main():
    from .sam3d_backend import configure_cuda

    configure_cuda()
    job = json.load(sys.stdin)
    out = Path(job["out"])
    count = job["scene"]["frames"]
    scene = _Scene(job, out)
    with _video(out, job["ffmpeg"], scene.width, scene.height, job["scene"]["fps"]) as stream:
        current = scene.world(0)
        for frame in range(count):
            future = scene.world(frame + 1) if scene.controls and frame + 1 < count else None
            rgb = scene.draw(frame, *current, future)
            stream.write(rgb.tobytes())
            if frame + 1 < count:
                current = future or scene.world(frame + 1)
            if (frame + 1) % 12 == 0 or frame + 1 == count:
                print(f"Rendered {frame + 1}/{count}", flush=True)


if __name__ == "__main__":
    main()
