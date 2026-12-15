"""JSON scene contract. Distances in meters, +Z up, quaternions in xyzw order."""

from dataclasses import dataclass, fields
from math import dist, hypot, isfinite

import numpy as np

Vec3 = tuple[float, float, float]
Quat = tuple[float, float, float, float]
ZERO = (0, 0, 0)
IDENTITY = (0, 0, 0, 1)

# Approximate per-body defaults for mass (kg), friction, restitution.
MATERIALS = {
    "generic": (1.0, 0.5, 0.35),
    "rubber": (0.62, 0.8, 0.83),
    "wood": (3.0, 0.55, 0.75),
    "fruit": (0.2, 0.3, 0.25),
    "metal": (2.0, 0.35, 0.55),
}


@dataclass(frozen=True)
class Gaussian:
    position: Vec3
    scale: Vec3
    rotation: Quat
    color: Vec3
    opacity: float
    shape: str
    texture: str


@dataclass(frozen=True)
class Object:
    id: str
    gaussians: tuple[Gaussian, ...]
    position: Vec3
    rotation: Quat
    material: str
    mass: float
    friction: float
    restitution: float
    initial_velocity: Vec3
    angular_velocity: Vec3
    gravity: bool


@dataclass(frozen=True)
class Camera:
    eye: Vec3
    target: Vec3
    up: Vec3
    fov_y: float


@dataclass(frozen=True)
class Scene:
    objects: tuple[Object, ...]
    camera: Camera
    width: int
    height: int
    fps: int
    frames: int
    substeps: int
    gravity: Vec3
    seed: int
    prompt: str


def _check_keys(data, cls, *extra):
    if not isinstance(data, dict):
        raise ValueError(f"expected a JSON object for {cls.__name__}")
    unknown = data.keys() - {f.name for f in fields(cls)} - set(extra)
    if unknown:
        raise ValueError(f"unknown {cls.__name__} fields: {sorted(unknown)}")


def _number(x, name, low=-1e6, high=1e6):
    if type(x) not in (int, float) or not low <= x <= high or not isfinite(x):
        raise ValueError(f"{name} must be a number in [{low}, {high}]")
    return float(x)


def _vec(x, name, n=3):
    if not isinstance(x, (list, tuple)) or len(x) != n:
        raise ValueError(f"{name} must contain {n} numbers")
    return tuple(_number(v, name) for v in x)


def _quat(data):
    q = _vec(data.get("rotation", IDENTITY), "rotation", 4)
    norm = hypot(*q)
    if norm < 1e-8:
        raise ValueError("rotation must be a nonzero xyzw quaternion")
    return tuple(v / norm for v in q)


def _gaussian(g, offset):
    _check_keys(g, Gaussian)
    p = _vec(g.get("position", ZERO), "position")
    scale = _vec(g.get("scale"), "scale")
    if min(scale) <= 0:
        raise ValueError("scale must be positive")
    uniform = len(set(scale)) == 1
    shape = g.get("shape", "sphere" if uniform else "box")
    if shape not in ("sphere", "box") or (shape == "sphere" and not uniform):
        raise ValueError("expected a box or a sphere with equal radii")
    texture = g.get("texture", "solid")
    if texture not in ("solid", "basketball") or (shape == "box" and texture != "solid"):
        raise ValueError("texture must be solid, or basketball on a sphere")
    color = _vec(g.get("color", (0.75, 0.75, 0.75)), "color")
    if min(color) < 0 or max(color) > 1:
        raise ValueError("color must be in [0, 1]")
    return Gaussian(tuple(a - b for a, b in zip(p, offset)), scale, _quat(g), color,
                    _number(g.get("opacity", 1), "opacity", 0, 1), shape, texture)


def _object(data):
    _check_keys(data, Object, "static", "motion")
    name = data.get("id")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("id must be a non-empty string")
    parts = data.get("gaussians")
    if not isinstance(parts, (list, tuple)) or not parts or not all(isinstance(g, dict) for g in parts):
        raise ValueError(f"{name} needs a non-empty list of gaussians")
    # createCollisionShapeArray in PyBullet 3.2.7 silently ignores parts after 16.
    if len(parts) > 16:
        raise ValueError(f"{name}: at most 16 physical gaussians per body")
    # Without an explicit origin, use the centroid and rotate about that pivot.
    if "position" in data:
        position = _vec(data["position"], "position")
        offset = ZERO
    else:
        centers = [_vec(g.get("position", ZERO), "position") for g in parts]
        position = offset = tuple(np.mean(centers, axis=0).tolist())
    material = data.get("material", "generic")
    if not isinstance(material, str) or material not in MATERIALS:
        raise ValueError(f"{name}: material must be one of {list(MATERIALS)}")
    mass, friction, restitution = MATERIALS[material]
    motion = data.get("motion", "rigid")
    if motion not in ("rigid", "free_fall", "static"):
        raise ValueError(f"{name}: unsupported motion {motion!r}")
    static = data.get("static", motion == "static" or data.get("mass") == 0)
    gravity = data.get("gravity", True)
    if type(static) is not bool or type(gravity) is not bool:
        raise ValueError("static and gravity must be booleans")
    if (motion == "static" and not static) or (motion == "free_fall" and (static or not gravity)):
        raise ValueError(f"{name}: inconsistent motion, static or gravity")
    v = _vec(data.get("initial_velocity", ZERO), "initial_velocity")
    w = _vec(data.get("angular_velocity", ZERO), "angular_velocity")
    if static and (any(v) or any(w)):
        raise ValueError(f"{name}: static bodies cannot have velocities")
    mass = _number(data.get("mass", 0 if static else mass), "mass", 0 if static else 1e-8)
    return Object(name, tuple(_gaussian(g, offset) for g in parts), position, _quat(data),
                  material, 0.0 if static else mass,
                  _number(data.get("friction", friction), "friction", 0),
                  _number(data.get("restitution", restitution), "restitution", 0, 1),
                  v, w, gravity)


def parse_scene(data: dict) -> Scene:
    _check_keys(data, Scene)
    raw = data.get("objects")
    if not isinstance(raw, (list, tuple)) or not raw:
        raise ValueError("objects must be a non-empty list")
    objects = tuple(_object(obj) for obj in raw)
    if len({obj.id for obj in objects}) != len(objects):
        raise ValueError("object ids must be unique")
    cam = data.get("camera", {})
    _check_keys(cam, Camera)
    eye = _vec(cam.get("eye", (1.8, -4.0, 2.2)), "eye")
    target = _vec(cam.get("target", (0, 0, 1)), "target")
    up = _vec(cam.get("up", (0, 0, 1)), "up")
    if dist(eye, target) < 1e-8 or np.linalg.norm(np.cross(np.subtract(target, eye), up)) < 1e-8:
        raise ValueError("camera needs distinct eye and target and a non-parallel up vector")
    camera = Camera(eye, target, up, _number(cam.get("fov_y", 35), "fov_y", 1, 175))

    def integer(key, default, low, high):
        x = data.get(key, default)
        if type(x) is not int or not low <= x <= high:
            raise ValueError(f"{key} must be an integer in [{low}, {high}]")
        return x

    width, height = integer("width", 480, 2, 4096), integer("height", 320, 2, 4096)
    if width % 2 or height % 2:
        raise ValueError("width and height must be even for yuv420p")
    prompt = data.get("prompt", "")
    if not isinstance(prompt, str):
        raise ValueError("prompt must be a string")
    return Scene(objects, camera, width, height, integer("fps", 24, 1, 240),
                 integer("frames", 72, 1, 10000), integer("substeps", 40, 1, 1000),
                 _vec(data.get("gravity", (0, 0, -9.81)), "gravity"),
                 integer("seed", 0, 0, 2**32 - 1), prompt)
