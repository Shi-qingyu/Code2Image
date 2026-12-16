"""Deterministic, fixed-step rigid transforms for the Gaussian scene."""

from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np
import pybullet as p

from .geometry import rotation
from .program import Action, Program
from .scene import Object, Scene, ZERO

# Keep the solver and the event logger on the same distance threshold. Bullet
# otherwise applies speculative impulses before nominal contact at small dt.
CONTACT_DISTANCE = 1e-7


@dataclass
class Trajectory:
    """World states indexed by [frame, object, component], with XYZW rotations."""

    positions: np.ndarray
    rotations: np.ndarray
    velocities: np.ndarray
    angular_velocities: np.ndarray
    contacts: list[dict]
    events: list[dict] = field(default_factory=list)


def _body(obj: Object, client: int) -> int:
    # Finite proxies, independent of the renderer's opacity and splat widths.
    parts = obj.gaussians
    shape = p.createCollisionShapeArray(
        shapeTypes=[p.GEOM_SPHERE if g.shape == "sphere" else p.GEOM_BOX for g in parts],
        radii=[g.scale[0] for g in parts],
        halfExtents=[g.scale for g in parts],
        collisionFramePositions=[g.position for g in parts],
        collisionFrameOrientations=[g.rotation for g in parts],
        physicsClientId=client,
    )
    body = p.createMultiBody(
        baseCollisionShapeIndex=shape,
        baseMass=obj.mass,
        basePosition=obj.position,
        baseOrientation=obj.rotation,
        physicsClientId=client,
    )
    p.changeDynamics(
        body, -1,
        lateralFriction=obj.friction,
        restitution=obj.restitution,
        contactProcessingThreshold=CONTACT_DISTANCE,
        linearDamping=0,
        angularDamping=0,
        physicsClientId=client,
    )
    if obj.mass > 0:
        p.resetBaseVelocity(
            body, obj.initial_velocity, obj.angular_velocity, physicsClientId=client
        )
    return body


def _contacts(client: int) -> dict:
    """Keep one point per body pair, ignoring separated points cached by Bullet."""
    pairs = {}
    for point in p.getContactPoints(physicsClientId=client):
        if point[8] <= CONTACT_DISTANCE:  # signed distance
            pair = tuple(sorted(point[1:3]))
            if pair not in pairs or pairs[pair][9] < point[9]:
                pairs[pair] = point
    return pairs


def validate_placement(scene: Scene, supports: dict[str, str]) -> None:
    """Check reconstructed starting poses with the solver's actual collision shapes."""
    client = p.connect(p.DIRECT)
    try:
        bodies = [(_body(obj, client), obj) for obj in scene.objects]
        tolerance = 1e-5
        pending = set(supports)
        for i, (a, left) in enumerate(bodies):
            for b, right in bodies[:i]:
                if not (left.mass or right.mass) and left.id not in pending and right.id not in pending:
                    continue
                points = p.getClosestPoints(a, b, tolerance, physicsClientId=client)
                if not points:
                    continue
                distance = min(point[8] for point in points)
                if distance < -tolerance:
                    raise ValueError(f"initial overlap between {left.id} and {right.id} "
                                     f"({-distance:.5g} m). Check position, scale and resting_on")
                # Bullet reports the contact normal on B pointing towards A.
                if supports.get(left.id) == right.id and any(pt[7][2] > 0.9 for pt in points):
                    pending.discard(left.id)
                if supports.get(right.id) == left.id and any(pt[7][2] < -0.9 for pt in points):
                    pending.discard(right.id)
        if pending:
            raise ValueError(f"missing horizontal support for {sorted(pending)}. "
                             "Check camera, object depths and support geometry")
    finally:
        p.disconnect(physicsClientId=client)


def _force(body, vector, client, local_point=None):
    pos, quat = p.getBasePositionAndOrientation(body, physicsClientId=client)
    if local_point is not None:
        # Follow the body each substep while keeping the force fixed in world space.
        pos = pos + rotation(quat) @ local_point
    p.applyExternalForce(body, -1, vector, pos, p.WORLD_FRAME, physicsClientId=client)


class _Controls:
    """Per-run state. Trigger counts and pending actions never mutate the program."""

    def __init__(self, program: Program, hz, bodies, client, events):
        self.client = client
        self.hz = hz
        self.bodies = bodies
        self.ids = {obj.id: body for body, obj in bodies.items()}
        self.events = events
        self.held = {}
        self.sustained = []
        self.schedule = defaultdict(list)
        self.triggers = defaultdict(list)
        self.counts = Counter()
        # Override velocities before storing them for release, in either source order.
        self.schedule[0] = sorted(program.initial, key=lambda item: item.name == "hold")
        for time, action in program.timed:
            step = int(time * hz)
            if step / hz < time:
                step += 1
            self.schedule[step].append(action)
        for a, b, n, action in program.contacts:
            pair = tuple(sorted((self.ids[a], self.ids[b])))
            self.triggers[pair, n].append(action)

    def contact(self, step, pair):
        self.counts[pair] += 1
        if actions := self.triggers.pop((pair, self.counts[pair]), None):
            self.schedule[step + 1].extend(actions)

    def apply(self, step):
        for action in self.schedule.pop(step, ()):
            self._start(step, action)
        if not self.sustained:
            return
        # A partial final substep contributes only its share of the impulse.
        pending = []
        for body, action, remaining in self.sustained:
            vector = np.asarray(action.vector) * min(1, remaining)
            if action.name == "torque":
                p.applyExternalTorque(body, -1, vector, p.WORLD_FRAME, physicsClientId=self.client)
            else:
                _force(body, vector, self.client, action.point)
            if remaining > 1:
                pending.append((body, action, remaining - 1))
        self.sustained = pending

    def _start(self, step, action: Action):
        client = self.client
        body = self.ids[action.target]
        name = action.name
        event = {"time": step / self.hz, "action": name, "target": action.target}
        if name == "hold":
            inertia = p.getDynamicsInfo(body, -1, physicsClientId=client)[2]
            self.held[body] = (inertia, p.getBaseVelocity(body, physicsClientId=client))
            p.resetBaseVelocity(body, ZERO, ZERO, physicsClientId=client)
            p.changeDynamics(body, -1, mass=0, physicsClientId=client)
        elif name == "release":
            if body not in self.held:
                return
            inertia, velocities = self.held.pop(body)
            p.changeDynamics(body, -1, mass=self.bodies[body].mass,
                             localInertiaDiagonal=inertia, physicsClientId=client)
            p.resetBaseVelocity(body, *velocities, physicsClientId=client)
        elif body in self.held:
            return
        elif name == "initial_velocity":
            p.resetBaseVelocity(body, linearVelocity=action.vector, physicsClientId=client)
        elif name == "initial_angular_velocity":
            p.resetBaseVelocity(body, angularVelocity=action.vector, physicsClientId=client)
        elif name == "impulse":
            velocity, _ = p.getBaseVelocity(body, physicsClientId=client)
            velocity = velocity + np.asarray(action.vector) / self.bodies[body].mass
            p.resetBaseVelocity(body, linearVelocity=velocity, physicsClientId=client)
        elif name in ("force", "force_at", "torque"):
            self.sustained.append((body, action, action.duration * self.hz))
            event["duration"] = action.duration
            if action.point is not None:
                event["point"] = list(action.point)
        if name not in ("hold", "release"):
            event["vector"] = list(action.vector)
        self.events.append(event)


def simulate(scene: Scene, *, program: Program | None = None) -> Trajectory:
    """Sample t = 0, 1/fps, ... and record contact onset at substep resolution."""
    dims = (scene.frames, len(scene.objects))
    result = Trajectory(
        positions=np.empty((*dims, 3)),
        rotations=np.empty((*dims, 4)),
        velocities=np.empty((*dims, 3)),
        angular_velocities=np.empty((*dims, 3)),
        contacts=[],
    )
    hz = scene.fps * scene.substeps
    dt = 1.0 / hz
    client = p.connect(p.DIRECT)
    try:
        # A small contact error reduction factor limits artificial bounce
        # from the solver's correction of penetration in discrete time.
        p.setPhysicsEngineParameter(
            fixedTimeStep=dt, deterministicOverlappingPairs=1,
            contactERP=0.01, contactSlop=CONTACT_DISTANCE, physicsClientId=client,
        )
        p.setGravity(*scene.gravity, physicsClientId=client)
        bodies = {_body(obj, client): obj for obj in scene.objects}
        controls = _Controls(program, hz, bodies, client, result.events) if program else None
        compensation = {
            body: -obj.mass * np.asarray(scene.gravity)
            for body, obj in bodies.items() if obj.mass > 0 and not obj.gravity
        }
        active = set()
        last = (scene.frames - 1) * scene.substeps
        for step in range(last + 1):
            if controls:
                controls.apply(step)
            frame, remainder = divmod(step, scene.substeps)
            if remainder == 0:
                for i, body in enumerate(bodies):
                    pos, rot = p.getBasePositionAndOrientation(body, physicsClientId=client)
                    vel, ang = p.getBaseVelocity(body, physicsClientId=client)
                    result.positions[frame, i], result.rotations[frame, i] = pos, rot
                    result.velocities[frame, i], result.angular_velocities[frame, i] = vel, ang
            # Bullet detects contacts before integrating each step. Check the
            # last sample separately without advancing beyond the video.
            if step == last:
                p.performCollisionDetection(physicsClientId=client)
            else:
                for body, force in compensation.items():
                    if not controls or body not in controls.held:
                        _force(body, force, client)
                p.stepSimulation(physicsClientId=client)
            pairs = _contacts(client)
            for a, b in sorted(pairs.keys() - active):
                point = pairs[a, b]
                if controls and controls.triggers and step < last:
                    controls.contact(step, (a, b))
                result.contacts.append({
                    "time": step * dt,
                    "a": bodies[a].id,
                    "b": bodies[b].id,
                    "position": [(x + y) / 2 for x, y in zip(point[5], point[6])],
                })
            active = set(pairs)
    finally:
        p.disconnect(physicsClientId=client)
    return result
