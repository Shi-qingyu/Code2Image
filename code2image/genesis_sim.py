"""Headless Genesis 0.3.14 worker. Input is scene and action data, never Python source.

One scene.step is one physics tick, so short contacts between output frames can
trigger actions. Distances are metres, times seconds and vectors world-space.
"""

from itertools import combinations
import json
import logging
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

import genesis as gs
import numpy as np
import torch


def _tensor(x):
    return torch.as_tensor(x, device=gs.device, dtype=gs.tc_float)


def _numpy(x):
    return x.detach().cpu().numpy()


def _fixed(body):
    return body["solver"] == "static" or body["fixed"]


def _quat(rotation, name):
    rotation = np.asarray(rotation, dtype=np.float64)
    if (rotation.shape != (3, 3) or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-4)
            or np.linalg.det(rotation) < 0):
        raise ValueError(f"{name}: invalid initial rotation")
    return tuple(map(float, gs.utils.geom.R_to_quat(rotation)))


def _mjcf(obj, fixed, density, path):
    """Keep every convex part as a separate geom on one rigid link.

    Body coordinates remain those of the renderer. MuJoCo computes the
    inertial frame (including an offset COM) from the part volumes.
    """
    def numbers(values):
        return " ".join(str(float(x)) for x in values)

    root = ET.Element("mujoco")
    body = ET.SubElement(ET.SubElement(root, "worldbody"), "body", name="assembly")
    if not fixed:
        # Genesis 0.3.14 requires a named joint when parsing MJCF.
        ET.SubElement(body, "freejoint", name="root")
    for i, part in enumerate(obj["parts"]):
        shape = part["shape"]
        x, y, z = np.asarray(part["size"]) / 2
        if shape == "sphere":
            size = (x,)
        elif shape == "cylinder":
            size = (x, z)
        elif shape == "capsule":
            # MJCF uses half the distance between cap centres.
            if z < x:
                raise ValueError(f"{obj['id']}: capsule shorter than its diameter")
            shape, size = ("sphere", (x,)) if z == x else ("capsule", (x, z - x))
        elif shape in ("box", "ellipsoid"):
            size = (x, y, z)
        else:
            raise ValueError(f"{obj['id']}: unsupported collision shape {shape!r}")
        ET.SubElement(body, "geom", name=f"part{i}", type=shape, size=numbers(size),
                      pos=numbers(part["offset"]), quat=numbers(_quat(part["rotation"], obj["id"])),
                      density=str(float(density)))
    ET.ElementTree(root).write(path)


def _morph(obj, fixed, *, path=None, density=1000.):
    pos, size = tuple(obj["position"]), tuple(obj["size"])
    pose = dict(pos=pos)
    if "rotation" in obj:
        pose["quat"] = _quat(obj["rotation"], obj["id"])
    if obj.get("parts"):
        if obj["shape"] == "cylinder":
            return gs.morphs.Cylinder(**pose, radius=size[0] / 2, height=size[2], fixed=fixed)
        if obj["shape"] in ("capsule", "ellipsoid", "compound"):
            _mjcf(obj, fixed, density, path)
            return gs.morphs.MJCF(file=str(path), **pose, default_armature=0., requires_jac_and_IK=False)
    if obj["shape"] == "plane":
        if not fixed:
            raise ValueError("Genesis planes must be static")
        return gs.morphs.Plane(**pose)
    if obj["shape"] == "sphere":
        return gs.morphs.Sphere(**pose, radius=size[0] / 2, fixed=fixed)
    if obj["shape"] == "box":
        return gs.morphs.Box(**pose, size=size, fixed=fixed)
    if obj["shape"] == "mesh" and obj["mesh"]:
        # Registration already put this OBJ in metres with Z up and a local origin.
        options = dict(convexify=True, decompose_object_error_threshold=0.) if obj.get("hollow") else {}
        return gs.morphs.Mesh(file=obj["mesh"], scale=obj.get("mesh_scale", 1.),
                              **pose, fixed=fixed, file_meshes_are_zup=True, **options)
    raise ValueError(f"{obj['id']}: missing mesh or unsupported shape {obj['shape']}")


def _material(body, cls, *, couple_mpm, dt, hollow_dx=None):
    if body["solver"] != "mpm":
        # Rigid contacts use _bounce. Only a mixed scene needs the MPM coupling law.
        # Coupling is evaluated at grid nodes. A thin wall can fall between
        # nodes entirely if the interaction distance is fixed in meters.
        options = dict(coup_softness=hollow_dx) if hollow_dx else {}
        return cls(rho=body["density"], friction=body["friction"], needs_coup=couple_mpm,
                   coup_friction=body["friction"],
                   coup_restitution=body["restitution"] if couple_mpm else 0.0, **options)
    if body["mass"] is not None or _fixed(body):
        raise ValueError("Use density for MPM and hold/release events to pin it")
    kwargs = dict(E=body["young"], nu=body["poisson"], rho=body["density"], sampler="regular")
    if body["material"] == "plastic":
        kwargs.update(use_von_mises=True, von_mises_yield_stress=body["yield_stress"])
    elif body["material"] == "sand":
        kwargs["friction_angle"] = body["friction_angle"]
    elif body["material"] == "liquid":
        # Liquid projects F to pure volume each tick. Its transient shear strain
        # is approximately dt * sym(grad v), so mu * dt approximates dynamic viscosity.
        viscosity = body.get("kinematic_viscosity", 0.)
        kwargs.update(viscous=viscosity > 0, mu=body["density"] * viscosity / dt)
    return cls(**kwargs)


def _domain(job):
    """Allow for a three-cell MPM boundary and room outside the initial object bounds."""
    if job.get("mpm_bounds") is not None:
        return job["mpm_bounds"]
    extents, levels = [], []
    for obj in job["scene"]["objects"]:
        if obj["shape"] == "plane":
            levels.append(obj["position"][2])
        else:
            center, half = np.array(obj["position"]), np.array(obj["size"]) / 2
            if "rotation" in obj:
                half = np.abs(obj["rotation"]) @ half
            extents.extend((center - half, center + half))
    lo, hi = np.min(extents, axis=0), np.max(extents, axis=0)
    lo[2] = min([lo[2], *levels])
    pad = max(0.3, 6 / job["grid_density"], 4 * job["particle_size"])
    return lo - pad, hi + pad


def _in_part(points, part, margin=0.):
    """Test body-local points against one oriented part, or a padded contact estimate."""
    p = np.abs((points - part["offset"]) @ part["rotation"])
    half = np.asarray(part["size"]) * .5
    shape = part["shape"]
    if shape == "box":
        return np.linalg.norm(np.maximum(p - half, 0.), axis=1) <= margin
    if shape in ("ellipsoid", "sphere"):
        return np.sum((p / (half + margin))**2, axis=1) <= 1.
    if shape == "cylinder":
        radius = np.linalg.norm(p[:, :2], axis=1)
        return np.hypot(np.maximum(radius - half[0], 0.), np.maximum(p[:, 2] - half[2], 0.)) <= margin
    if shape == "capsule":
        p[:, 2] = np.maximum(p[:, 2] - (half[2] - half[0]), 0.)
        return np.linalg.norm(p, axis=1) <= half[0] + margin
    raise ValueError(f"Unknown particle shape {shape!r}")


def _sample_parts(obj, spacing):
    """One regular lattice for the entire union, with stable material-point IDs."""
    # Sample in body space so that changing an initial pose preserves particle
    # topology. Each occupied cell contributes one particle of volume spacing³.
    counts = np.maximum(1, np.floor(np.asarray(obj["size"]) / spacing + .5).astype(int))
    center = (counts - 1) / 2
    batches = []
    # Bound the temporary memory used by point-in-solid tests.
    total = math.prod(map(int, counts))
    for start in range(0, total, 65536):
        idx = np.arange(start, min(total, start + 65536))
        points = (np.column_stack(np.unravel_index(idx, counts)) - center) * spacing
        inside = np.zeros(len(points), dtype=bool)
        for part in obj["parts"]:
            inside |= _in_part(points, part)
        if inside.any():
            batches.append(points[inside])
    if not batches:
        raise ValueError(f"{obj['id']}: no particles inside geometry, decrease --particle-size")
    R = np.asarray(obj.get("rotation", np.eye(3)))
    return np.concatenate(batches) @ R.T + obj["position"]


def _build(job, material_types):
    bodies = job["program"]["bodies"]
    fps, steps = job["scene"]["fps"], job["substeps"]
    soft = [b for b in bodies.values() if b["solver"] == "mpm"]
    options = {}
    if soft:
        lower, upper = _domain(job)
        density = job["grid_density"]
        options["mpm_options"] = gs.options.MPMOptions(
            grid_density=density, particle_size=job["particle_size"],
            lower_bound=tuple(lower), upper_bound=tuple(upper))
        # Genesis suggests dt <= 0.02 * dx. Further limit it for stiff materials.
        for b in soft:
            nu = b["poisson"]
            speed = math.sqrt(b["young"] * (1 - nu) / (b["density"] * (1 + nu) * (1 - 2 * nu)))
            speed += math.dist(b["velocity"], (0, 0, 0))
            steps = max(steps, math.ceil(density / fps * max(51, speed / 0.4)))
            if b["material"] == "liquid":
                steps = max(steps, math.ceil(8 * b.get("kinematic_viscosity", 0.) * density**2 / fps))
    dt = 1.0 / (fps * steps)
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=dt, substeps=1, gravity=tuple(job["program"]["gravity"])),
        coupler_options=gs.options.LegacyCouplerOptions(rigid_mpm=bool(soft)),
        profiling_options=gs.options.ProfilingOptions(show_FPS=False),
        show_viewer=False, **options)
    materials = dict(rigid=gs.materials.Rigid, elastic=gs.materials.MPM.Elastic,
                     plastic=gs.materials.MPM.ElastoPlastic, sand=gs.materials.MPM.Sand,
                     liquid=gs.materials.MPM.Liquid)
    entities, particles = {}, {}
    # Genesis parses MJCF at add_entity. Recreate it on every build from
    # the current edited geometry, including any resized or replaced parts.
    with TemporaryDirectory() as folder:
        for i, obj in enumerate(job["scene"]["objects"]):
            name = obj["id"]
            b = bodies[name]
            cls = material_types[name] if material_types is not None else materials[b["material"]]
            material = _material(b, cls, couple_mpm=bool(soft), dt=dt,
                                 hollow_dx=1 / density if soft and obj.get("hollow") else None)
            if obj.get("parts") and b["solver"] == "mpm":
                # Use the same allocation path as a Genesis emitter. No mesh
                # resampling, skin vertices or duplicate particles in overlaps.
                particles[name] = _sample_parts(obj, job["particle_size"]).astype(gs.np_float)
                morph = gs.morphs.Nowhere(n_particles=len(particles[name]))
            else:
                morph = _morph(obj, _fixed(b), path=Path(folder) / f"{i}.xml", density=b["density"])
            entities[name] = scene.add_entity(
                morph=morph, material=material, vis_mode="particle" if b["solver"] == "mpm" else "visual")
    # Genesis 0.3.14 eagerly builds an EGL renderer even with show_viewer=False.
    # Rasterizer.build() returns early with no context. Detach only this scene's
    # camera rasterizer, leaving the visualizer's own context and lifecycle intact.
    # All video frames and controls are rendered separately by genesis_render.
    vis = scene.visualizer
    if vis.viewer is None and not vis.cameras:
        vis.rasterizer._context = None
    scene.build(n_envs=0)
    for name, points in particles.items():
        entity = entities[name]
        if not entity.solver.boundary.is_inside(points):
            raise ValueError(f"{name}: particles outside the MPM domain, enlarge --mpm-bounds")
        entity.set_particles_pos(_tensor(points))
        entity.set_particles_active(gs.ACTIVE)
    return scene, entities, steps, dt


def _arms(entity):
    pos = entity.get_particles_pos()
    return pos - pos.mean(0)


def _initialize(entities, bodies, particle_size):
    masses = {}
    for name, e in entities.items():
        b = bodies[name]
        if _fixed(b):
            continue
        if b["solver"] == "mpm":
            # Genesis uses rho * particle_size**3 as each particle's physical mass.
            masses[name] = e.n_particles * b["density"] * particle_size**3
            r = _arms(e)
            angular = _tensor(b["angular_velocity"]).expand_as(r)
            e.set_particles_vel(_tensor(b["velocity"]) + torch.linalg.cross(angular, r))
        else:
            if b["mass"] is not None:
                e.set_mass(float(b["mass"]))
            masses[name] = float(e.get_mass())
            # Free joints use world-space translation and link-local spin.
            angular = gs.utils.geom.quat_to_R(e.get_quat()).T @ _tensor(b["angular_velocity"])
            e.set_dofs_velocity(torch.cat((_tensor(b["velocity"]), angular)))
    return masses


def _save_frame(folder, frame, bodies, entities, removed=None):
    data = {}
    if removed is not None:
        for name in removed:
            data[name + "__pos"] = np.zeros(3, np.float32)
            data[name + "__rot"] = np.eye(3, dtype=np.float32)
            data[name + "__present"] = False
    for name, e in entities.items():
        if removed is not None:
            data[name + "__present"] = True
        if bodies[name]["solver"] == "mpm":
            state = e.get_state()
            data[name + "__particles"] = _numpy(state.pos).reshape(-1, 3)
            # The solver's constitutive F includes the material-specific projection
            # (e.g. volume-only for liquid). Preserve particle ordering across frames.
            data[name + "__F"] = _numpy(state.F).reshape(-1, 3, 3)
            # 0.3.14 retains every query for backward(). This worker is forward-only.
            e._queried_states.clear()
        else:
            data[name + "__pos"] = _numpy(e.get_pos()).reshape(3)
            data[name + "__rot"] = _numpy(gs.utils.geom.quat_to_R(e.get_quat())).reshape(3, 3)
    for key, value in data.items():
        if not np.isfinite(value).all():
            raise FloatingPointError(f"{key} diverged at frame {frame}. Increase physics substeps.")
    np.savez(folder / f"{frame:05d}.npz", **data)
    return data


def _record_liquid_volume(history, data):
    """Volume relative to rest, diagnostic only. Particles have equal rest volumes."""
    for name, ratios in history.items():
        F = data.get(name + "__F")
        if F is None or not len(F):
            ratios.append(None)  # Keep frame indices aligned after removal.
            continue
        ratio = np.linalg.det(np.asarray(F, dtype=np.float64)).mean()
        ratios.append(float(ratio) if np.isfinite(ratio) else None)


def _particle_proximity(world, data, spacing):
    """Frame-level geometry estimates only. Never feed these back into solver triggers."""
    from scipy.spatial import cKDTree

    pairs = set()
    for a, b in combinations(sorted(world.objects), 2):
        if a not in world.soft and b not in world.soft:
            continue
        if a not in world.soft:
            a, b = b, a
        pts = data[a + "__particles"]
        obj = world.objects[b]
        if b in world.soft:
            tree = cKDTree(data[b + "__particles"])
            near = np.isfinite(tree.query(pts, distance_upper_bound=1.5 * spacing)[0]).any()
        else:
            local = (pts - data[b + "__pos"]) @ data[b + "__rot"]
            if obj["shape"] == "plane":
                near = local[:, 2].min() <= spacing
            elif obj.get("parts"):
                near = any(_in_part(local, part, spacing).any() for part in obj["parts"])
            elif obj["shape"] == "sphere":
                near = np.linalg.norm(local, axis=1).min() <= obj["size"][0] / 2 + spacing
            else:
                # Mesh geometry is approximated by its oriented box for diagnostics.
                gap = np.maximum(np.abs(local) - .5 * np.asarray(obj["size"]), 0.)
                near = np.linalg.norm(gap, axis=1).min() <= spacing
        if near:
            pairs.add(tuple(sorted((a, b))))
    return pairs


def _change_velocity(e, soft, vector, *, additive):
    """Change the linear velocity while retaining spin and internal particle motion."""
    if soft:
        velocity = e.get_particles_vel()
        delta = vector if additive else vector - velocity.mean(0)
        e.set_particles_vel(velocity + delta)
    else:
        velocity = e.get_dofs_velocity().clone()
        velocity[:3] = velocity[:3] + vector if additive else vector
        e.set_dofs_velocity(velocity)


def _mpm_wrench(e, mass, force, torque, dt):
    # Distribute the angular impulse about the current particle centroid using
    # the point-mass inertia tensor. A pure couple adds no net translation.
    dv = force * (dt / mass)
    if torque is not None:
        r = _arms(e)
        moment = r.T @ r
        inertia = (torch.eye(3, device=r.device) * moment.trace() - moment) * (mass / len(r))
        dw = torch.linalg.pinv(inertia, hermitian=True) @ (torque * dt)
        dv = dv + torch.linalg.cross(dw.expand_as(r), r)
    e.set_particles_vel(e.get_particles_vel() + dv)


def _contain(world):
    """Supplement grid coupling at sub-cell walls without resetting particle history."""
    from .video_edit.interventions import project_fill

    for name in world.soft:
        container = world.objects[name].get("fill", {}).get("container")
        cavity = world.objects.get(container, {}).get("cavity")
        if not cavity:
            continue
        e, vessel = world.entities[name], world.entities[container]
        solver, tick = e.solver, e.sim.cur_substep_local
        state = solver.get_state(tick)
        block = slice(e.particle_start, e.particle_start + e.n_particles)
        # set_particles_pos would reset F, C and Jp. Update only pos/vel in
        # a complete solver snapshot, preserving every other body's state.
        pos = state.pos.as_subclass(torch.Tensor)[0, block]
        vel = state.vel.as_subclass(torch.Tensor)[0, block]
        R = gs.utils.geom.quat_to_R(vessel.get_quat())
        origin = vessel.get_pos()
        offset = pos - origin
        wall = vessel.get_vel() + torch.linalg.cross(vessel.get_ang().expand_as(offset), offset)
        local, relative = offset @ R, (vel - wall) @ R
        if name not in world.fills:
            widths = _tensor(cavity["half_widths"])
            xy = local[:, :2] / widths
            radius = torch.linalg.vector_norm(xy, dim=1) if cavity["section"] == "round" else xy.abs().amax(1)
            inside = (radius <= 1) & (local[:, 2] >= cavity["bottom"]) & (local[:, 2] < cavity["rim"])
        else:
            widths, inside = world.fills[name]
        next_inside = project_fill(local, relative, inside, widths, cavity)
        world.fills[name] = widths, next_inside
        pos.copy_(local @ R.T + origin)
        vel.copy_(relative @ R.T + wall)
        solver.set_state(tick, state)


def _normal(a, b, objects, entities, contact):
    """One representative contact normal, oriented from b towards a."""
    if objects[b]["shape"] == "plane":
        return _tensor([0, 0, 1])
    if objects[a]["shape"] == "plane":
        return _tensor([0, 0, -1])
    pa, pb = entities[a].get_pos(), entities[b].get_pos()
    delta = pa - pb
    if "normal" in contact:
        normal = contact["normal"].mean(0)
    elif objects[a]["shape"] == "sphere":
        normal = pa - contact["position"].mean(0)
    elif objects[b]["shape"] == "sphere":
        normal = contact["position"].mean(0) - pb
    else:
        # Some collider builds report only the resultant reaction.
        sign = torch.where(contact["link_a"] == entities[a].base_link_idx, 1, -1)
        normal = (sign.reshape(-1, 1) * contact["force_a"]).sum(0)
    normal = torch.where(normal.norm() > 1e-8, normal, delta)
    normal = torch.where(normal.dot(delta) < 0, -normal, normal)
    return normal / normal.norm().clamp_min(1e-8)


class _Simulation:
    def __init__(self, job, scene, entities, steps, dt):
        self.scene, self.entities = scene, entities
        self.steps, self.dt = steps, dt
        self.bodies = job["program"]["bodies"]
        self.objects = {obj["id"]: obj for obj in job["scene"]["objects"]}
        self.soft = {k for k, b in self.bodies.items() if b["solver"] == "mpm"}
        self.fills = {}
        self.masses = _initialize(entities, self.bodies, job["particle_size"])
        self.held = {}
        self.active = []
        self.pending = dict(enumerate(job["program"]["events"]))
        self.controlled = set()
        self.contacting = set()
        self.counts = {pair: 0 for pair in combinations(sorted(self.objects.keys() - self.soft), 2)
                       if any(k in self.masses for k in pair)}
        for ev in self.pending.values():
            if ev["target"] not in self.masses:
                raise ValueError(f"Cannot control fixed body {ev['target']}")
            if ev["contact"] and tuple(sorted(ev["contact"][:2])) not in self.counts:
                raise ValueError("Contact triggers require two rigid bodies, at least one movable")
            if ev["action"] in ("force", "torque") and ev["duration"] <= 0:
                raise ValueError("A force or torque needs a positive duration")
        self.log = dict(dt=dt, substeps=steps, masses_kg=self.masses, events=[], contacts=[])

    def _pin(self, name):
        # Enforce a world-space pose/particle constraint at every physics tick.
        target, _ = self.held[name]
        e = self.entities[name]
        if name in self.soft:
            e.set_particles_pos(target)
            e.set_particles_vel(torch.zeros_like(target))
        else:
            e.set_qpos(target, zero_velocity=True)

    def triggers(self, tick):
        t = tick * self.dt
        for name, (_, stop) in list(self.held.items()):
            if stop <= t + 1e-10:
                del self.held[name]
        for index, ev in list(self.pending.items()):
            if ev["contact"]:
                a, b, number = ev["contact"]
                if self.counts[tuple(sorted((a, b)))] < number:
                    continue
            elif ev["time"] > t + 1e-10:
                continue
            name, action = ev["target"], ev["action"]
            e = self.entities[name]
            stop = t + ev["duration"]
            if action == "release":
                self.held.pop(name, None)
            elif action == "hold":
                target = e.get_particles_pos() if name in self.soft else e.get_qpos()
                self.held[name] = (target.clone(), stop if ev["duration"] > 0 else math.inf)
                self._pin(name)
            elif name in self.held:
                raise ValueError(f"Release {name} before applying {action} at t={t:g}")
            elif action == "impulse":
                _change_velocity(e, name in self.soft, _tensor(ev["vector"]) / self.masses[name],
                                 additive=True)
            elif action == "velocity" and not ev["duration"]:
                _change_velocity(e, name in self.soft, _tensor(ev["vector"]), additive=False)
            elif action in ("force", "torque", "velocity"):
                self.active.append((stop, name, action, _tensor(ev["vector"])))
            else:
                raise ValueError(f"Unknown action {action!r}")
            del self.pending[index]
            self.log["events"].append(dict(index=index, event=ev, fired_at=t, frame=tick / self.steps))

    def _drive(self, t):
        self.active = [item for item in self.active if item[0] > t + 1e-10]
        forces, torques = {}, {}
        for stop, name, action, vector in self.active:
            if name in self.held:
                continue
            if action == "velocity":
                _change_velocity(self.entities[name], name in self.soft, vector, additive=False)
                continue
            # Preserve integrated impulse when a duration ends inside this step.
            target = forces if action == "force" else torques
            target[name] = target.get(name, 0) + vector * min(1.0, (stop - t) / self.dt)
        driven = forces.keys() | torques.keys()
        for name in self.controlled | driven:
            e = self.entities[name]
            force = forces.get(name, _tensor([0, 0, 0]))
            torque = torques.get(name)
            if name in self.soft:
                _mpm_wrench(e, self.masses[name], force, torque, self.dt)
            else:
                # The angular DOFs of a free joint rotate with the link.
                local = gs.utils.geom.quat_to_R(e.get_quat()).T @ torque if torque is not None else force * 0
                e.control_dofs_force(torch.cat((force, local)))
        # Rigid controls persist in Genesis. Reset them on the first inactive tick.
        self.controlled = driven - self.soft

    def _bounce(self, pair, contact, before):
        # coup_restitution handles MPM coupling only. For a fresh rigid impact
        # correct just the *missing* normal separation speed after Genesis's
        # contact solve. This center-of-mass correction leaves spin to Genesis.
        a, b = pair
        coef = max(self.bodies[k]["restitution"] for k in pair)
        if coef <= 0:
            return 0.0
        normal = _normal(a, b, self.objects, self.entities, contact)
        inv = {k: 1 / self.masses[k] if k in self.masses and k not in self.held else 0 for k in pair}
        if not sum(inv.values()):
            return 0.0
        initial, final = 0.0, 0.0
        for name, sign in ((a, 1), (b, -1)):
            if inv[name]:
                initial += sign * float(normal.dot(before[name]))
                final += sign * float(normal.dot(self.entities[name].get_vel()))
        if initial >= -0.1:
            return 0.0
        impulse = max(0.0, -coef * initial - final) / sum(inv.values())
        for name, sign in ((a, 1), (b, -1)):
            if impulse and inv[name]:
                dv = normal * (sign * impulse * inv[name])
                _change_velocity(self.entities[name], False, dv, additive=True)
        return impulse

    def advance(self, tick):
        self._drive(tick * self.dt)
        moving = self.masses.keys() - self.soft - self.held.keys()
        before = {k: self.entities[k].get_vel().clone() for k in moving} if self.counts else {}
        self.scene.step(update_visualizer=False)
        if self.soft:
            _contain(self)
        # Read all pairs before changing any velocities or constrained poses.
        current = set()
        arrivals = {}
        for pair in self.counts:
            a, b = pair
            contact = self.entities[a].get_contacts(with_entity=self.entities[b])
            if len(contact["geom_a"]):
                current.add(pair)
                if pair not in self.contacting:
                    arrivals[pair] = contact
        for pair, contact in arrivals.items():
            self.counts[pair] += 1
            impulse = self._bounce(pair, contact, before)
            self.log["contacts"].append(dict(pair=pair, number=self.counts[pair],
                                             time=(tick + 1) * self.dt, normal_impulse_correction=impulse))
        self.contacting = current
        for k in self.held:
            self._pin(k)


def simulate(job, material_types=None):
    """Run one deterministic-seed job in a fresh Genesis process."""
    out = Path(job["out"])
    folder = out / "motion"
    folder.mkdir(parents=True, exist_ok=True)
    backend = {"gpu": gs.gpu, "cpu": gs.cpu}[job["backend"]]
    gs.init(backend=backend, seed=job["seed"], logging_level=logging.WARNING)
    try:
        world = _Simulation(job, *_build(job, material_types))
        timeline, removed, volumes = {}, None, {}
        if job.get("video_edit"):
            from .video_edit.interventions import schedule, intervene
            timeline = schedule(job)
            removed = set()
            world.log["interventions"] = []
            volumes = {k: [] for k in world.soft if world.objects[k].get("parts")
                       and world.bodies[k]["material"] == "liquid"}
            if volumes:
                world.log["liquid_volume_ratio"] = volumes
        frames, steps = job["scene"]["frames"], world.steps
        print(f"Genesis: {frames} frames, {steps} ticks/frame, dt={world.dt:g}s", flush=True)
        # Material changes may alter the stable step size. Recompute ticks from
        # video time so the prefix and all later intervention times stay exact.
        nearby = set()
        for frame in range(frames):
            edits = timeline.get(frame * job["substeps"])
            if edits:
                world = intervene(job, world, edits, removed)
                world.log.setdefault("step_changes", []).append(
                    dict(frame=frame, substeps=world.steps, dt=world.dt))
            start = frame * world.steps
            for tick in range(start, start + (world.steps if frame + 1 < frames else 1)):
                world.triggers(tick)
                if tick == start:
                    data = _save_frame(folder, frame, world.bodies, world.entities, removed)
                    _record_liquid_volume(volumes, data)
                    if world.soft and job.get("video_edit"):
                        current = _particle_proximity(world, data, job["particle_size"])
                        for pair in sorted(current - nearby):
                            world.log["contacts"].append(dict(pair=pair, time=frame / job["scene"]["fps"],
                                                              method="particle_proximity"))
                        nearby = current
                if frame + 1 < frames and world.masses:
                    world.advance(tick)
        world.log["unfired"] = [dict(index=i, event=ev) for i, ev in world.pending.items()]
        (out / "events.json").write_text(json.dumps(world.log, indent=2, allow_nan=False) + "\n")
        return world.log
    finally:
        gs.destroy()


if __name__ == "__main__":
    simulate(json.load(sys.stdin))
