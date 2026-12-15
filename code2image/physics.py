"""Deterministic, fixed-step rigid transforms for the Gaussian scene."""

from dataclasses import dataclass

import numpy as np
import pybullet as p

from .scene import Object, Scene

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


def simulate(scene: Scene) -> Trajectory:
    """Sample t = 0, 1/fps, ... and record contact onset at substep resolution."""
    dims = (scene.frames, len(scene.objects))
    result = Trajectory(
        positions=np.empty((*dims, 3)),
        rotations=np.empty((*dims, 4)),
        velocities=np.empty((*dims, 3)),
        angular_velocities=np.empty((*dims, 3)),
        contacts=[],
    )
    dt = 1.0 / (scene.fps * scene.substeps)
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
        # Apply at the center of mass in world space so cancellation adds no torque.
        compensation = {
            body: -obj.mass * np.asarray(scene.gravity)
            for body, obj in bodies.items() if obj.mass > 0 and not obj.gravity
        }
        active = set()
        last = (scene.frames - 1) * scene.substeps
        for step in range(last + 1):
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
                    pos, _ = p.getBasePositionAndOrientation(body, physicsClientId=client)
                    p.applyExternalForce(
                        body, -1, force, pos, p.WORLD_FRAME, physicsClientId=client
                    )
                p.stepSimulation(physicsClientId=client)
            pairs = _contacts(client)
            for a, b in sorted(pairs.keys() - active):
                point = pairs[a, b]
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
