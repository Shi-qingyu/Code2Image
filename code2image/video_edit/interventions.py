"""Apply edits at exact video frame boundaries in the Genesis worker."""

from ..genesis_program import ACTIVE_FIELDS, MATERIAL_FIELDS, number


def schedule(job):
    timeline = {}
    program = job["program"]
    bodies = program["bodies"]
    removed = set()
    previous = 0
    for edit in job.get("interventions", []):
        frame, name = edit["frame_index"], edit["object_id"]
        if type(frame) is not int or not 0 < frame < job["scene"]["frames"] or frame < previous:
            raise ValueError("Expected ordered interventions at frames 1 through T-1")
        if name not in bodies or name in removed:
            raise ValueError(f"Missing body for timed edit: {name}")
        if edit["op"] == "remove":
            removed.add(name)
        elif edit["op"] == "set":
            field = edit["property"]
            body = bodies[name]
            props = (ACTIVE_FIELDS[body["material"]] if body["solver"] == "mpm"
                     else ("mass", "friction", "restitution"))
            if field not in props or (field == "mass" and body["fixed"]):
                raise ValueError(f"Unsupported timed edit {name}.{field}")
            number(edit["value"], field, *MATERIAL_FIELDS[field][1:])
        else:
            raise ValueError("Only removal and material changes are supported mid-clip")
        timeline.setdefault(frame * job["substeps"], []).append(edit)
        previous = frame
    return timeline


def _survives(event, removed):
    return event["target"] not in removed and not removed.intersection((event["contact"] or [])[:2])


def project_fill(points, velocity, inside, widths, cavity):
    """Resolve residual penetration in vessel coordinates, with an open top."""
    import torch

    xy, z = points[:, :2], points[:, 2]
    below = z < cavity["rim"]
    active = inside & below
    if cavity["section"] == "round":
        radius = torch.linalg.vector_norm(xy / widths, dim=1)
        outside = radius > 1
        normal = torch.nn.functional.normalize(xy / widths.square(), dim=1)
        hit = active & outside
        xy.div_(torch.where(hit, radius, 1.)[:, None])
        outward = (velocity[:, :2] * normal).sum(1).clamp_min(0)
        velocity[:, :2] -= normal * (hit * outward)[:, None]
    else:
        outside = (xy.abs() > widths).any(dim=1)
        hit = active[:, None] & (xy.abs() > widths)
        velocity[:, :2].masked_fill_(hit & (xy * velocity[:, :2] > 0), 0.)
        xy.copy_(torch.where(hit, xy.clamp(-widths, widths), xy))
    floor = active & (z < cavity["bottom"])
    z.masked_fill_(floor, cavity["bottom"])
    velocity[:, 2].masked_fill_(floor & (velocity[:, 2] < 0), 0.)
    # Particles which leave through the rim may fall outside or re-enter.
    return below & (inside | (~outside & (z >= cavity["bottom"])))


def _restore_particles(entities, snapshots):
    """Genesis 0.3.14 stores all bodies in one solver with per-entity offsets."""
    if not snapshots:
        return
    solver = entities[next(iter(snapshots))].solver
    state = solver.get_state(0)
    for name, saved in snapshots.items():
        entity = entities[name]
        if entity.n_particles != saved.pos.shape[1]:
            raise RuntimeError(f"{name}: particle topology changed during intervention")
        block = slice(entity.particle_start, entity.particle_start + entity.n_particles)
        # Positions and velocities alone would erase elastic strain and plastic history.
        for key in ("pos", "vel", "F", "C", "Jp", "active"):
            # Genesis tensors carry their originating scene. This replay is forward-only.
            getattr(state, key)[:, block].copy_(getattr(saved, key).detach())
    solver.set_state(0, state)


def _rebuild(job, world, removed):
    """Rebuild colliders/materials without advancing time or resetting surviving bodies."""
    import torch
    from ..genesis_sim import _build, _domain

    def remaining(items):
        return {name: v for name, v in items.items() if name not in removed}

    bodies = remaining(world.bodies)
    objects = remaining(world.objects)
    masses = remaining(world.masses)
    pending = {i: item for i, item in world.pending.items() if _survives(item, removed)}
    if masses:
        # No frame or internal physics tick elapses while the world is replaced.
        state = {k: (world.entities[k].get_qpos().detach().clone(),
                     world.entities[k].get_dofs_velocity().detach().clone()) for k in masses.keys() - world.soft}
        particles = {k: world.entities[k].get_state() for k in world.soft - removed}
        next_job = dict(job, scene=dict(job["scene"], objects=list(objects.values())),
                        program=dict(job["program"], bodies=bodies, events=[]))
        if particles:
            next_job["mpm_bounds"] = _domain(job)
        world.scene.destroy()
        new = type(world)(next_job, *_build(next_job, None))
        _restore_particles(new.entities, particles)
        for name, (q, v) in state.items():
            entity = new.entities[name]
            entity.set_qpos(q, zero_velocity=True)
            entity.set_dofs_velocity(v)
            if (not torch.allclose(entity.get_qpos(), q, atol=1e-5) or
                    not torch.allclose(entity.get_dofs_velocity(), v, atol=1e-5)):
                raise RuntimeError(f"Failed to restore rigid state for {name}")
        new.log = world.log
    else:
        # No later step is required if only static supports remain.
        new = world
        new.soft = set()
        new.entities = remaining(world.entities)
        new.objects, new.bodies, new.masses = objects, bodies, masses
    new.fills = remaining(world.fills)
    new.counts = {pair: count for pair, count in world.counts.items()
                  if not removed.intersection(pair)}
    new.contacting = world.contacting.intersection(new.counts)
    new.pending = pending
    new.held = {name: (pose.detach(), stop) for name, (pose, stop) in remaining(world.held).items()}
    new.active = [item for item in world.active if item[1] not in removed]
    new.controlled = world.controlled - removed
    return new


def intervene(job, world, edits, removed):
    rebuild = False
    for edit in edits:
        name = edit["object_id"]
        if edit["op"] == "remove":
            removed.add(name)
            rebuild = True
        else:
            field, value = edit["property"], float(edit["value"])
            if world.soft and (name in world.soft or field in ("friction", "restitution")):
                # Both particle properties and rigid coupling coefficients are compiled.
                rebuild = True
            elif field == "mass":
                world.entities[name].set_mass(value)
                world.masses[name] = float(world.entities[name].get_mass())
            elif field == "friction":
                world.entities[name].set_friction(value)
            # Restitution is read from the current body on every new contact.
            world.bodies[name][field] = value
        world.log["interventions"].append(edit)
    return _rebuild(job, world, removed) if rebuild else world
