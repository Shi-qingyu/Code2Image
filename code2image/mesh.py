"""Headless triangle-mesh controls with object-space textures."""

import numpy as np
import pybullet as p
from PIL import Image

from .geometry import rotation, shade, spheres, texture


def _sphere_mesh(rings=32, sides=64):
    # The built-in Bullet sphere is visibly faceted at this scale.
    theta, phi = np.meshgrid(np.linspace(0, np.pi, rings + 1),
                             np.linspace(0, 2 * np.pi, sides, endpoint=False),
                             indexing="ij")
    vertices = np.stack([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi),
                         np.cos(theta)], axis=-1).reshape(-1, 3)
    i = np.arange(rings * sides).reshape(rings, sides)
    j = np.roll(i, -1, axis=1)
    triangles = np.stack([i, i + sides, j, j, i + sides, j + sides], axis=-1)
    return vertices.tolist(), triangles.ravel().tolist()


class MeshRenderer:
    """Use TinyRenderer for visibility, then shade visible surface points.

    The two controls share tessellation, camera, rasterization and lights.
    A sphere's orientation only affects its texture, keeping the mesh silhouette
    invariant under spin even for a finite number of triangles.
    """

    near, far = 0.01, 1000.0

    def __init__(self, scene, view, K, textured: bool):
        self.scene = scene
        self.textured = textured
        # Supersample small drafts to reduce aliasing of rotating seams.
        self.factor = s = 2 if scene.width * scene.height <= 512**2 else 1
        h, w = scene.height * s, scene.width * s
        K = np.array(K, dtype=float, copy=True)
        K[:2] *= s
        K[:2, 2] += (s - 1) / 2
        self.view = (np.diag([1, -1, -1, 1]) @ view).T.ravel().tolist()
        # TinyRenderer samples integer viewport coordinates and flips the
        # output vertically. Match the pinhole camera's integer pixel centers.
        a, b = self.near, self.far
        self.projection = np.array([
            [2 * K[0, 0] / w, 0, 1 - 2 * K[0, 2] / w, 0],
            [0, 2 * K[1, 1] / h, 2 * (K[1, 2] + 1) / h - 1, 0],
            [0, 0, (b + a) / (a - b), 2 * a * b / (a - b)],
            [0, 0, -1, 0],
        ]).T.ravel().tolist()
        u, v, c = np.linalg.inv(K).T @ view[:3, :3]
        self.cols = np.arange(w)[:, None] * u
        self.rows = np.arange(h)[:, None] * v + c
        self.eye = -view[:3, :3].T @ view[:3, 3]

    def __enter__(self):
        self.client = p.connect(p.DIRECT)
        self.parts = []
        try:
            vertices, indices = _sphere_mesh()
            for i, obj in enumerate(self.scene.objects):
                for g in obj.gaussians:
                    if g.opacity == 0:
                        continue
                    if g.shape == "sphere":
                        shape = p.createVisualShape(
                            p.GEOM_MESH, meshScale=g.scale, vertices=vertices,
                            indices=indices, physicsClientId=self.client,
                        )
                    else:
                        shape = p.createVisualShape(
                            p.GEOM_BOX, halfExtents=g.scale, physicsClientId=self.client
                        )
                    body = p.createMultiBody(baseVisualShapeIndex=shape, physicsClientId=self.client)
                    self.parts.append((i, g, body))
        except Exception:
            p.disconnect(self.client)
            raise
        return self

    def __exit__(self, *args):
        p.disconnect(self.client)

    def render(self, positions, rotations, background):
        occluders = spheres(self.scene, positions, rotations)
        poses = []
        for i, g, body in self.parts:
            center, q = p.multiplyTransforms(
                positions[i], rotations[i], g.position, g.rotation
            )
            mesh_q = (0, 0, 0, 1) if g.shape == "sphere" else q
            p.resetBasePositionAndOrientation(body, center, mesh_q, physicsClientId=self.client)
            poses.append((center, rotation(q)))

        _, _, _, depth, labels = p.getCameraImage(
            len(self.cols), len(self.rows), self.view, self.projection,
            renderer=p.ER_TINY_RENDERER, shadow=0, physicsClientId=self.client,
        )
        s = self.factor
        image = background.repeat(s, 0).repeat(s, 1) if s > 1 else background.copy()
        for (_, g, body), (center, R) in zip(self.parts, poses):
            y, x = np.nonzero(labels == body)
            if not len(x):
                continue
            # Invert the OpenGL depth buffer to obtain camera-space z.
            d = depth[y, x].astype(float)
            z = 1 / ((1 - d) / self.near + d / self.far)
            offset = self.eye - center + z[:, None] * (self.cols[x] + self.rows[y])
            if g.shape == "sphere":
                normal = offset / np.linalg.norm(offset, axis=1, keepdims=True)
                local = normal @ R
            else:
                local = (offset @ R) / g.scale
                axes = np.abs(local).argmax(axis=1)
                signs = np.sign(local[np.arange(len(axes)), axes])
                normal = R.T[axes] * signs[:, None]
            if self.textured:
                color = texture(local, g.color, g.texture)
            else:
                color = np.full_like(normal, 0.72)
            lit = shade(color, normal, center + offset, occluders)
            image[y, x] = np.rint(255 * lit).astype(np.uint8)
        if s > 1:
            return np.array(Image.fromarray(image).reduce(s))
        return image
