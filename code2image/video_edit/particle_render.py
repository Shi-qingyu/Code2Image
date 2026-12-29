"""CPU surface rendering of MPM material points in the primitive camera."""

import numpy as np


def _colors(obj, particles):
    """Bind part colors once in the initial body frame, then follow particle IDs."""
    parts = obj["parts"]
    if len(parts) == 1:
        return np.broadcast_to(np.asarray(parts[0]["color"], float), particles.shape)
    local = (particles - obj["position"]) @ obj.get("rotation", np.eye(3))
    best = np.full(len(local), np.inf)
    colors = np.empty_like(local, dtype=float)
    for part in parts:
        p = (local - part["offset"]) @ part["rotation"]
        half = np.asarray(part["size"]) / 2
        shape = part["shape"]
        # A value <= 1 is inside this part. Overlaps go to the innermost part.
        if shape == "box":
            distance = np.abs(p / half).max(axis=1)
        elif shape == "cylinder":
            distance = np.maximum(np.linalg.norm(p[:, :2], axis=1) / half[0], abs(p[:, 2]) / half[2])
        elif shape == "capsule":
            length = half[2] - half[0]
            p[:, 2] -= p[:, 2].clip(-length, length)
            distance = np.linalg.norm(p, axis=1) / half[0]
        else:
            distance = np.linalg.norm(p / half, axis=1)
        closer = distance < best
        colors[closer] = part["color"]
        best = np.minimum(best, distance)
    return colors


def _in_cavity(local, cavity):
    xy = local[:, :2] / cavity["half_widths"]
    distance = np.linalg.norm(xy, axis=1) if cavity["section"] == "round" else abs(xy).max(axis=1)
    return (distance <= 1. + 1e-6) & (local[:, 2] >= cavity["bottom"] - 1e-6)


def _rasterize(center, axes, metric, K, rays, depth, vessel):
    """Find the nearest ellipsoid surface for each visible pixel.

    Columns of axes are the deformed semiaxes, or a single radius for
    spheres. Bounds are conservative away from the optical axis as well.
    """
    h, w = depth.shape
    z = center[:, 2:]
    uv = (center @ K[:2].T) / z
    projection = K[:2] - uv[..., None] * K[2]
    if metric is None:
        dz = axes
        bound = np.linalg.norm(projection, axis=2) * axes
        mc, constant = center, axes[:, 0]**2
    else:
        dz = np.linalg.norm(axes[:, 2], axis=1, keepdims=True)
        bound = np.linalg.norm(projection @ axes, axis=2)
        mc, constant = np.einsum("nij,nj->ni", metric, center), 1.
    radius = bound / np.maximum(z - dz, 1e-6)
    start = np.ceil(uv - radius).clip(0, [w, h]).astype(int)
    end = (np.floor(uv + radius) + 1).clip(0, [w, h]).astype(int)
    width, height = (end - start).T
    front = z[:, 0] - dz[:, 0]
    order = np.argsort(front)
    areas = (width * height)[order]
    ends = areas.cumsum()
    starts = ends - areas
    surface = np.full(depth.shape, np.inf)
    owner = np.empty(depth.shape, dtype=np.int32)
    if vessel is not None:
        cavity, origin, rotation = vessel
        local = (center - origin) @ rotation
        contained = _in_cavity(local, cavity) & (local[:, 2] < cavity["rim"])
    # The quadratic (t*ray - center)' metric (t*ray - center) = constant yields
    # camera-space Z. Bound peak memory independently of the particle count.
    c = np.einsum("ni,ni->n", center, mc) - constant
    batch = 131072
    for i in range(0, ends[-1], batch):
        index = np.arange(i, min(i + batch, ends[-1]))
        group = np.searchsorted(ends, index, side="right")
        particle = order[group]
        row, col = np.divmod(index - starts[group], width[particle])
        x, y = start[particle, 0] + col, start[particle, 1] + row
        # Reject buried material points before evaluating their ray quadratics.
        possible = front[particle] < np.minimum(depth[y, x], surface[y, x])
        x, y, particle = x[possible], y[possible], particle[possible]
        if not len(particle):
            continue
        ray = rays[y, x]
        a = (np.einsum("ni,ni->n", ray, ray) if metric is None else
             np.einsum("ni,nij,nj->n", ray, metric[particle], ray))
        b = np.einsum("ni,ni->n", ray, mc[particle])
        disc = b*b - a*c[particle]
        entry = (b - np.sqrt(np.maximum(disc, 0.))) / a
        hit = (disc >= 0) & (entry > 1e-5) & (entry < depth[y, x])
        if vessel is not None:
            # A particle's surface can extend through a thin side or floor.
            # Keep splashes above the lip and leave escaped particles alone.
            check = hit & contained[particle]
            points = (ray[check] * entry[check, None] - origin) @ rotation
            hit[check] = _in_cavity(points, cavity) | (points[:, 2] >= cavity["rim"])
        x, y, entry = x[hit], y[hit], entry[hit]
        np.minimum.at(surface, (y, x), entry)
        nearest = entry == surface[y, x]
        owner[y[nearest], x[nearest]] = particle[hit][nearest]
    return surface, owner


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-15)


def _smooth_normals(surface, y, x, raw, K, spacing):
    """Filter depth for shading only, rejecting missing and distant samples."""
    h, w = surface.shape
    scale = K[0, 0] * spacing / np.median(surface[y, x])

    def neighbors(dx, dy):
        z = surface[y, x]
        left = surface[(y - dy).clip(0, h - 1), (x - dx).clip(0, w - 1)]
        right = surface[(y + dy).clip(0, h - 1), (x + dx).clip(0, w - 1)]
        valid = np.isfinite(left) & np.isfinite(right)

        # Smooth falloff avoids contour lines at steep depth gradients.
        def mix(other):
            delta = np.where(np.isfinite(other), other - z, 0.)
            return z + delta * np.clip(2. - abs(delta) / spacing, 0., 1.)

        return mix(left), mix(right), valid

    # A coarse-to-fine filter scales with the projected particle spacing.
    step = 2 ** int(np.log2(np.clip(.85 * scale, 1, 32)))
    while step:
        for dx, dy in ((step, 0), (0, step)):
            a, b, _ = neighbors(dx, dy)
            surface[y, x] = .5 * surface[y, x] + .25 * (a + b)
        step //= 2
    left, right, horizontal = neighbors(1, 0)
    top, bottom, vertical = neighbors(0, 1)
    du, dv = .5 * (right - left), .5 * (bottom - top)
    # Perspective surface normal, oriented toward the camera. Keep the true
    # ellipsoid normal at silhouettes and isolated spray droplets.
    gradient = np.column_stack((du, dv, -surface[y, x] - x * du - y * dv))
    normal = _unit(gradient @ K)
    return np.where((horizontal & vertical)[:, None], normal, raw)


def _shade(material, color, normal, rays):
    light = np.array([-.48, -.64, -.6])
    eye = -_unit(rays)
    diffuse = .56 - .08 * normal[:, 1] + .49 * np.maximum(normal @ light, 0.)
    highlight = np.maximum(np.einsum("ij,ij->i", normal, _unit(eye + light)), 0.)
    strength, exponent = {"sand": (.025, 6), "elastic": (.11, 14),
                          "plastic": (.24, 32), "liquid": (.64, 52)}[material]
    gloss = strength * highlight**exponent
    if material == "liquid":
        grazing = 1 - np.clip(np.einsum("ij,ij->i", normal, eye), 0., 1.)
        gloss += .32 * grazing**3 + .075 * np.maximum(-normal[:, 1], 0.)**2
    rgb = color * diffuse[:, None] + gloss[:, None]
    return np.rint(rgb.clip(0., 1.) * 255).astype(np.uint8)


class ParticleBody:
    """Material points retain their color as the solver moves and deforms them."""

    def __init__(self, obj, material, spacing):
        if material not in ("liquid", "elastic", "plastic", "sand"):
            raise ValueError(f"Unknown particle material {material!r}")
        if not np.isfinite(spacing) or spacing <= 0:
            raise ValueError("Expected positive particle spacing in metres")
        self.obj, self.material, self.spacing = obj, material, spacing
        self.container = (obj.get("fill") or {}).get("container")
        self.colors = None

    def draw(self, image, depth, K, view, rays, particles, gradients, vessel=None):
        if (particles.ndim != 2 or particles.shape[1] != 3 or not len(particles)
                or gradients.shape != (len(particles), 3, 3) or not np.isfinite(particles).all()
                or not np.isfinite(gradients).all()):
            raise ValueError(f"{self.obj['id']}: invalid MPM frame")
        if self.colors is None:
            self.colors = _colors(self.obj, particles)
            if self.material == "sand":
                # Stable grain-to-grain variation, independent of the camera or frame.
                self.colors = self.colors * np.random.default_rng(0).uniform(.74, 1.14, (len(particles), 1))
        if len(particles) != len(self.colors):
            raise ValueError(f"{self.obj['id']}: inconsistent particle count")
        rotation = view[:3, :3]
        center = particles @ rotation.T + view[:3, 3]
        positive = center[:, 2] > 1e-5
        if not positive.any():
            return
        center = center[positive]
        # A deformed rest sphere is an ellipsoid with axes U * singular values
        # of the solver's world-space F. Clamp collapsed or extreme gradients
        # in the renderer only and give distant particles subpixel coverage.
        gradients = gradients[positive]
        # Genesis liquid projects F onto sI. In that case the semiaxes
        # are identical in every camera, so skip the SVD and matrix gathers.
        if np.array_equal(gradients, gradients[:, :1, :1] * np.eye(3)):
            U, stretch = None, np.abs(gradients[:, 0, :1]).astype(float)
        else:
            U, stretch, _ = np.linalg.svd(rotation @ gradients)
        if self.material == "liquid":
            # Liquid F stores only the constitutive volume projection. It can
            # approach zero on impact, even in a densely populated puddle.
            lengths = 1.12 * self.spacing * stretch.clip(1., 1.6)
        else:
            radius = self.spacing * (.62 if self.material == "sand" else .93)
            lengths = radius * stretch.clip(.25, 3.)
        lengths = np.maximum(lengths, .65 * center[:, 2:] / min(K[0, 0], K[1, 1]))
        axes, metric = lengths, None
        if U is not None:
            axes = U * lengths[:, None, :]
            inverse = U / lengths[:, None, :]
            metric = inverse @ inverse.transpose(0, 2, 1)
        surface, owner = _rasterize(center, axes, metric, K, rays, depth, vessel)
        y, x = np.nonzero(np.isfinite(surface))
        if not len(y):
            return
        ids = owner[y, x]
        depth[y, x] = surface[y, x]
        local = rays[y, x] * surface[y, x, None] - center[ids]
        normal = _unit(local if metric is None else np.einsum("nij,nj->ni", metric[ids], local))
        if self.material != "sand":
            normal = _smooth_normals(surface, y, x, normal, K, self.spacing)
        image[y, x] = _shade(self.material, self.colors[positive][ids], normal, rays[y, x])
