"""Parse the small physics control language into inert, immutable data."""

import ast
from dataclasses import dataclass

from .scene import Scene, Vec3, ZERO


SYNTAX = """Write one statement per line, up to 64 statements and 8192 characters.
Use pass alone for no controls. Only positional arguments and literal values are
allowed. Use existing quoted object IDs. Only dynamic bodies can be controlled.
Use [x, y, z] lists of finite numbers with absolute value <= 1e6. All vectors
are in world coordinates except the local application point of force_at.

Initial calls, at most once per type per body:
initial_velocity('ball', [0.6, 0, 0])  # override velocity in m/s
initial_angular_velocity('ball', [0, 5, 0])  # override spin in rad/s
hold('block')  # pin the body until released, deferring its initial velocities

Each trigger fires at most once. Use at ONLY for explicit times in seconds:
at(0.2, release('block'))
at(0.4, force('block', [2, 0, 0], 0.1))
at(0.5, torque('block', [0, 0, 0.1], 0.2))
at(1.0, force_at('block', [2, 0, 0], [0, 0.1, 0], 0.1))

at(seconds, action) runs at the first substep at or after the requested time.
on_contact(id1, id2, n, action) runs one substep after the nth contact begins
between two distinct bodies in either order. Static observers are allowed.
Use a positive integer n. A persistent contact counts once.
Use release(id) for a held body. Other actions started while held are ignored.
impulse(id, vector) in N*s and force(id, vector, duration) in N act at the
center of mass. torque(id, vector, duration) applies a world torque in N*m.
force_at(id, vector, point, duration) applies a world force in N at a local
point in meters relative to the center of mass. The point rotates with the
body, so an off-center push can spin the body. Use positive durations in seconds.
Times and durations cannot exceed the last frame time (frames - 1) / fps.
Use nonnegative times. The simulation stops at the last sample.

For collision triggers always use on_contact. An impulse takes NO duration.
Example in another scene: "冰球从静止下落，第三次触地时沿 +Y 方向施加 0.3 N·s 冲量。"
initial_velocity('puck', [0, 0, 0])
initial_angular_velocity('puck', [0, 0, 0])
on_contact('puck', 'floor', 3, impulse('puck', [0, 0.3, 0]))
Use the IDs, occurrence number and vectors of the user's task, not the example."""


@dataclass(frozen=True)
class Action:
    name: str
    target: str
    vector: Vec3 = ZERO
    duration: float = 0.0
    point: Vec3 | None = None


@dataclass(frozen=True)
class Program:
    source: str
    initial: tuple[Action, ...]
    timed: tuple[tuple[float, Action], ...]
    contacts: tuple[tuple[str, str, int, Action], ...]


_INITIAL = {"initial_velocity": 2, "initial_angular_velocity": 2, "hold": 1}
_STATEMENTS = {**_INITIAL, "at": 2, "on_contact": 4}
_ACTIONS = {"impulse": 2, "force": 3, "force_at": 4, "torque": 3, "release": 1}


def _call(node, arities):
    if (not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name)
            or node.func.id not in arities):
        raise ValueError(f"expected a call to one of {', '.join(arities)}")
    name = node.func.id
    if node.keywords or len(node.args) != arities[name]:
        raise ValueError(f"{name} expects {arities[name]} positional arguments")
    return name, node.args


def _number(node):
    sign = 1
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        sign = -1 if isinstance(node.op, ast.USub) else 1
        node = node.operand
    if (not isinstance(node, ast.Constant) or type(node.value) not in (int, float)
            or not -1e6 <= node.value <= 1e6):
        raise ValueError("expected a finite numeric literal in [-1e6, 1e6]")
    return sign * float(node.value)


def _vector(node):
    if not isinstance(node, ast.List) or len(node.elts) != 3:
        raise ValueError("expected a vector [x, y, z]")
    return tuple(_number(v) for v in node.elts)


def parse_program(source: str, scene: Scene) -> Program:
    """Read only whitelisted calls and literals. Never execute model output."""
    if not isinstance(source, str) or len(source) > 8192:
        raise ValueError("program must be a string of at most 8192 characters")
    lines = [(i, line.strip()) for i, line in enumerate(source.splitlines(), 1)
             if line.strip() and not line.lstrip().startswith("#")]
    if not 1 <= len(lines) <= 64:
        raise ValueError("expected 1 to 64 statements, or pass for no controls")
    objects = {obj.id: obj for obj in scene.objects}
    end = (scene.frames - 1) / scene.fps
    initial, timed, contacts = [], [], []
    seen = set()

    def object_id(node):
        if not isinstance(node, ast.Constant) or not isinstance(node.value, str):
            raise ValueError("expected a quoted object id")
        if node.value not in objects:
            raise ValueError(f"unknown object id {node.value!r}")
        return node.value

    def action(name, args):
        target = object_id(args[0])
        if objects[target].mass == 0:
            raise ValueError(f"cannot control static body {target!r}")
        if name in ("hold", "release"):
            return Action(name, target)
        vector = _vector(args[1])
        point = _vector(args[2]) if name == "force_at" else None
        duration = 0.0
        if name in ("force", "force_at", "torque"):
            duration = _number(args[-1])
            if not 0 < duration <= end:
                raise ValueError(f"{name} duration must be in (0, {end}] seconds")
        return Action(name, target, vector, duration, point)

    for lineno, line in lines:
        try:
            statements = ast.parse(line).body
            if len(lines) == 1 and len(statements) == 1 and isinstance(statements[0], ast.Pass):
                break
            if len(statements) != 1 or not isinstance(statements[0], ast.Expr):
                raise ValueError("expected one physics call per line")
            name, args = _call(statements[0].value, _STATEMENTS)
            if name in _INITIAL:
                item = action(name, args)
                if (name, item.target) in seen:
                    raise ValueError(f"duplicate {name} for {item.target!r}")
                seen.add((name, item.target))
                initial.append(item)
            elif name == "at":
                time = _number(args[0])
                if not 0 <= time <= end:
                    raise ValueError(f"time must be in [0, {end}] seconds")
                timed.append((time, action(*_call(args[1], _ACTIONS))))
            else:
                a, b = object_id(args[0]), object_id(args[1])
                if a == b:
                    raise ValueError("contact requires two distinct bodies")
                n = args[2]
                if not isinstance(n, ast.Constant) or type(n.value) is not int or n.value <= 0:
                    raise ValueError("contact count must be a positive integer")
                contacts.append((a, b, n.value, action(*_call(args[3], _ACTIONS))))
        except (SyntaxError, ValueError, RecursionError) as exc:
            raise ValueError(f"program line {lineno}: {exc}") from exc
    for *_, item in timed + contacts:
        if item.name == "release" and ("hold", item.target) not in seen:
            raise ValueError(f"release requires hold for {item.target!r}")
    return Program(source, tuple(initial), tuple(timed), tuple(contacts))
