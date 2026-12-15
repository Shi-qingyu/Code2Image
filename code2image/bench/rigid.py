"""Hand-authored initial conditions for a small VideoPhy-1 rigid-body pilot.

IDs are zero-based ordinals after deduplicating the public test CSV's captions
in file order. These are authored proxy scenes, not dataset annotations.
"""

IDS = (11, 64, 99, 227, 265, 307, 314, 321)
TEAL = (0.2, 0.68, 0.68)
CREAM = (0.97, 0.87, 0.68)
RED = (0.87, 0.23, 0.12)
OAK = (0.65, 0.43, 0.25)
STONE = (0.39, 0.49, 0.56)


def _box(scale, color, z=0):
    return dict(shape="box", position=[0, 0, z], scale=scale, color=color)


def _body(name, x, z, *parts, **dynamics):
    return dict(id=name, position=[x, 0, z], gaussians=list(parts), **dynamics)


def _floor(length, color=STONE, **params):
    return _body("floor", 0, -0.04, _box([length, length*0.5, 0.04], color),
                 static=True, **params)


def _book(x, z, **params):
    return _body("book", x, z, _box([0.105, 0.142, 0.014], CREAM),
                 _box([0.11, 0.15, 0.003], RED, 0.017),
                 _box([0.11, 0.15, 0.003], RED, -0.017), mass=0.4, **params)


def scene_for(index: int) -> dict:
    """Construct a fresh JSON-compatible scene with SI units and a fixed camera."""
    if index == 11:
        eye, target = [0.62, -2.35, 1.08], [0, 0, 0.48]
        objects = [
            _body("bottle", -0.42, 0.76, _box([0.055, 0.055, 0.12], TEAL),
                  _box([0.025, 0.025, 0.03], TEAL, 0.15),
                  _box([0.028, 0.028, 0.015], CREAM, 0.195),
                  mass=0.45, initial_velocity=[0.36, 0, 0], friction=0.12),
            _body("table", -0.6, 0.6, _box([0.45, 0.39, 0.04], OAK),
                  _box([0.18, 0.25, 0.28], OAK, -0.32), static=True, friction=0.12),
            _floor(1.9),
        ]
    elif index == 64:
        eye, target = [0.1, -1.25, 0.76], [0, 0, 0.03]
        objects = [
            _book(-0.38, 0.02, initial_velocity=[0.50, 0, 0], friction=0.08),
            _body("glass_table", 0, -0.02, _box([0.64, 0.38, 0.02], (0.50, 0.83, 0.91)),
                  static=True, friction=0.2),
        ]
    elif index == 99:
        eye, target = [0.58, -1.4, 0.69], [0, 0, 0.32]
        objects = [
            _body("brick", 0, 0.6, _box([0.125, 0.064, 0.043], RED), mass=2,
                  rotation=[0, 0, 0.13, 1], restitution=0.3),
            _body("lower_brick", 0, 0.043, _box([0.125, 0.064, 0.043], (0.69, 0.32, 0.18)),
                  mass=2, restitution=0.4),
            _floor(0.95),
        ]
    elif index == 227:
        eye, target = [0.32, -3.9, 1.52], [0, 0, 0.8]
        objects = [
            _body("ball", -0.94, 1.5, dict(scale=[0.13]*3, color=(1, 0.42, 0.12),
                  texture="basketball"), material="rubber", restitution=0.93,
                  initial_velocity=[0.36, 0, 0], angular_velocity=[0, 0.36/0.13, 0]),
            _floor(2.5, TEAL, restitution=0.98),
        ]
    elif index == 265:
        eye, target = [0, -0.36, 0.13], [0, 0, 0.025]
        # Inset sugar spots stay away from the contact circle as the ball rolls.
        spots = [dict(position=[x, -0.021, 0.008], scale=[0.005]*3, color=CREAM)
                 for x in (-0.01, 0.01)]
        objects = [
            _body("candy", -0.1, 0.025, dict(scale=[0.025]*3, color=(1, 0.07, 0.22)),
                  *spots, mass=0.02, initial_velocity=[0.032, 0, 0], angular_velocity=[0, 1.28, 0]),
            _floor(0.45, TEAL),
        ]
    elif index == 307:
        eye, target = [0.14, -0.88, 0.34], [0.045, 0, 0.12]
        stack = [_box([0.115, 0.145, 0.019], color, 0.019 + 0.038*i)
                 for i, color in enumerate((OAK, CREAM, TEAL, CREAM))]
        objects = [
            _body("apple", -0.09, 0.197, dict(scale=[0.045]*3, color=RED),
                  _box([0.004, 0.004, 0.01], OAK, 0.052), material="fruit",
                  initial_velocity=[0.135, 0, 0], angular_velocity=[0, 3, 0]),
            _body("books", -0.09, 0, *stack, static=True),
            _floor(0.75),
        ]
    elif index == 314:
        eye, target = [0.45, -1.95, 0.84], [0, 0, 0.43]
        objects = [
            _book(-0.09, 0.78, initial_velocity=[0.22, 0, 0], angular_velocity=[0, 6, 0.3]),
            _floor(1.4, OAK),
        ]
    elif index == 321:
        eye, target = [0.53, -1.1, 0.52], [0, 0, 0.085]
        objects = [
            _body(f"domino_{i}", -0.352 + 0.088*i, 0.092,
                  _box([0.012, 0.05, 0.092], RED if i % 2 else CREAM),
                  mass=0.1, friction=0.65, restitution=0.1)
            for i in range(8)
        ]
        # Push only the first tile, with the bottom edge initially at rest.
        objects[0].update(initial_velocity=[0.092*1.5, 0, 0], angular_velocity=[0, 1.5, 0])
        objects.append(_body("table", 0, -0.035, _box([0.62, 0.3, 0.035], TEAL),
                             static=True, friction=0.75))
    else:
        raise ValueError(f"VideoPhy caption {index} has no rigid pilot scene")
    return dict(width=448, height=252, fps=24, frames=124,
                camera=dict(eye=eye, target=target, fov_y=30), objects=objects)
