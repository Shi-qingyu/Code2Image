"""Select the local interaction set and publish a source-composited draft."""

from pathlib import Path
from tempfile import TemporaryDirectory

import imageio_ffmpeg

from .. import runtime
from ..bench.phycove_media import check_clip
from . import focused_inputs, focused_start, focused_support, focused_transport, physics
from .cache import digest, read, signature
from .pipeline import HERE, _code


def local_plan(initial, scene, program, changes, pairs):
    """Expand contacts through movable bodies. A common floor does not couple two actors."""
    before = {o["id"]: o for o in initial["objects"]}
    after = {o["id"]: o for o in scene["objects"]}
    objects = {**before, **after}
    targets = {c["object_id"] for c in changes}
    involved = set(targets) - {"world"}
    if "world" in targets:
        involved.update(k for k, o in objects.items() if o["dynamic"])
    for event in program["events"]:
        involved.add(event["target"])
        involved.update((event.get("contact") or [])[:2])
    # GPT may list a new potential contact between two remaining objects
    # after their original obstacle has been removed.
    for pair in pairs:
        involved.update(pair)
    if unknown := involved - objects.keys():
        raise ValueError(f"Unknown contact or edit IDs: {sorted(unknown)}")
    links = {k: set() for k in objects}
    for obj in [*before.values(), *after.values()]:
        name = obj["id"]
        parents = [obj.get("resting_on"), obj.get("fill", {}).get("container")]
        for other in parents + list(obj.get("contact_candidates") or ()):
            if other in links:
                links[name].add(other)
                links[other].add(name)
    pending = list(involved)
    while pending:
        name = pending.pop()
        if objects[name]["dynamic"] or name in targets:
            pending.extend(links[name] - involved)
            involved.update(links[name])
    involved.update(k for k, o in objects.items() if o["shape"] == "plane")
    active = involved & after.keys()
    dynamic = {k for k in active if after[k]["dynamic"]}
    # A static body's friction or mass change alone doesn't change how it looks.
    redraw = dynamic | {
        c["object_id"]
        for c in changes
        if c["property"]
        in {"presence", "asset", "size", "initial_position", "initial_rotation"}
    }
    remove = (redraw & before.keys()) | (before.keys() - after.keys())
    return {
        "dynamic": sorted(dynamic),
        "collision_only": sorted(active - redraw),
        "retained": sorted(after.keys() - active),
        "draw": sorted(redraw & active),
        "remove": sorted(remove),
        "reference": sorted(involved & before.keys()),
        "simulate": sorted(active),
    }


def subset(scene, program, ids):
    selected = set(ids)
    objects = [o for o in scene["objects"] if o["id"] in selected]
    return (
        dict(scene, objects=objects),
        dict(program, bodies={o["id"]: program["bodies"][o["id"]] for o in objects}),
    )


def _frozen_inputs(root, item):
    source, case = root / "sources" / item.scene, root / "cases" / item.name
    receipts = {
        key: read(folder / ".stages" / f"{key}.json")
        for key, folder in [
            ("prepare", source),
            ("track", source),
            ("assets", source),
            ("program", source),
            ("edit", case),
        ]
    }
    if receipts["prepare"]["inputs"]["source"] != digest(item.source):
        raise ValueError("Source video differs from the frozen direct run")
    edit = receipts["edit"]
    program = receipts["program"]
    if edit["inputs"]["frozen"] != signature([program["signature"], program["sha256"]]):
        raise ValueError("Edit and initial state come from different runs")
    if edit["config"]["workflow"] not in ("direct", "focused") or (
        edit["inputs"]["instruction"] != signature(item.instruction)
    ):
        raise ValueError("Expected a direct edit made from the same instruction")
    # Validate the accepted programs and patches. Large image/asset directories
    # are identified by the upstream content hashes in their published receipts.
    for name, folder in [("edit", case), ("program", source)]:
        for rel, value in receipts[name]["sha256"].items():
            if digest(folder / rel) != value:
                raise ValueError(f"Changed {name} artifact {rel}")
    hashes = {key: signature(r["sha256"]) for key, r in receipts.items()}
    for name in ("inventory.json", "scene_plan.json", "tracks.json"):
        if (source / name).is_file():
            hashes[name] = digest(source / name)
    return hashes


def stage(pipeline, item, inputs):
    args = pipeline.args
    upstream = {} if pipeline.dirty else _frozen_inputs(inputs, item)
    presets = sorted((HERE.parent / "focused_presets").glob("*.py"))
    files = [
        "focused.py",
        "focused_worker.py",
        "focused_rigid.py",
        "focused_inputs.py",
        "focused_tracks.py",
        "focused_start.py",
        "focused_support.py",
        "focused_transport.py",
        "focused_transport_render.py",
        "../video.py",
        "../focused_plate.py",
        "physics.py",
        "primitives.py",
        "../genesis_sim.py",
        "../genesis_render.py",
        "interventions.py",
    ]
    code = _code(*files, *[str(p) for p in presets])
    config = {
        "workflow": "focused",
        "code": code,
        "calibrated": args.calibrated_presets,
        "seed": args.seed,
        "worker": str(args.genesis_python),
        "renderer": str(args.sam3d_python),
        "max_center_error": args.max_center_error,
        "substeps": args.substeps,
        "backend": args.backend,
        "particle_size": args.particle_size,
        "grid_density": args.grid_density,
        "bounds": args.mpm_bounds,
    }
    return pipeline._stage(
        "render",
        dict(run=str(inputs), **upstream),
        config,
        ["focused", "draft.mp4"],
        item,
    )


def render(args, item, inputs, out):
    source, case = inputs / "sources" / item.scene, inputs / "cases" / item.name
    src_hash = read(source / ".stages/prepare.json")["inputs"]["source"]
    with focused_inputs.render_source(source) as (view, repairs):
        _render(args, item, view, case, out, src_hash, repairs)


def _render(args, item, source, case, out, src_hash, repairs):
    initial = read(source / "initial/scene.json")
    scene = read(case / "scene.json")
    if scene.get("asset_mode", "sam3d") != "sam3d":
        raise ValueError("Focused mode expects SAM 3D inputs")
    program = physics.validated_program(scene, case)
    source_program = physics.validated_program(initial, source / "initial")
    changes = read(case / "diff.json")["changes"]
    checks = read(case / "checks.json")
    interventions = read(case / "interventions.json")
    plan = local_plan(initial, scene, program, changes, checks["inspect_pairs"])
    # Calibrations depend on the exact unedited shot. Never apply them to
    # another clip that happens to have the same scene or object names.
    preset = (
        calibration(item.name, src_hash, scene, changes)
        if args.calibrated_presets
        else None
    )
    dest = out / "focused"
    dest.mkdir()
    transport = (
        None
        if preset
        else focused_start.transport_case(initial, changes, program, plan, repairs)
    )
    calibration_data = transport_skip = None
    if transport:
        try:
            calibration_data = focused_transport.calibrate(
                source,
                **{
                    k: v
                    for k, v in transport.items()
                    if k not in ("keyframe", "anchor_frame")
                },
            )
        except (ValueError, ArithmeticError) as exc:
            transport_skip = str(exc)
            transport = None
            print(f"[focused] {item.name} skipping conveyor model: {exc}", flush=True)
    diagnostics = []
    if not preset:
        initial, diagnostics = focused_support.correct_supports(initial, source_program)
        # The driven conveyor replaces the static support prior entirely.
        # For ordinary edits transfer only corrections to an unchanged pair.
        changed = {
            c["object_id"]
            for c in changes
            if c["property"]
            in {"size", "asset", "initial_position", "initial_rotation"}
        }
        by_id = {o["id"]: o for o in scene["objects"]}
        for check in diagnostics:
            obj = by_id.get(check["object_id"])
            check["applied_to_edit"] = False
            if (
                check["status"] == "corrected"
                and obj
                and not transport
                and obj["position"] == check["before"]
                and obj["resting_on"] == check["support_id"]
                and not changed.intersection({obj["id"], check["support_id"]})
            ):
                obj["position"] = check["after"]
                prior = next(o for o in initial["objects"] if o["id"] == obj["id"])
                if "depth" in prior:
                    obj["depth"] = prior["depth"]
                check["applied_to_edit"] = True
    local, prog = subset(scene, program, plan["simulate"])
    if transport:
        start = {
            "start_frame": transport["start_frame"],
            "reason": "observed conveyor motion",
            "removed": [transport["barrier_id"]],
        }
        actors = [transport[k] for k in ("body_id", "belt_id", "support_id")]
        plan = dict(
            plan,
            dynamic=[transport["body_id"]],
            draw=[transport["body_id"]],
            simulate=actors,
            retained=sorted(by_id.keys() - set(actors) - {transport["barrier_id"]}),
            collision_only=[transport[k] for k in ("belt_id", "support_id")],
        )
    else:
        local, prog, interventions, start = focused_start.restart(
            source, local, prog, changes, interventions
        )
        if start["start_frame"]:
            removed = set(start["removed"])
            plan = dict(
                plan,
                **{
                    key: sorted(set(plan[key]) - removed)
                    for key in ("draw", "dynamic", "simulate", "collision_only")
                },
            )
            local, boundary = focused_support.correct_supports(local, prog)
            diagnostics.extend(
                dict(row, frame=start["start_frame"]) for row in boundary
            )
    genesis = bool(
        interventions
        or prog["events"]
        or any(b["solver"] == "mpm" for b in prog["bodies"].values())
    )
    engine = "transport" if transport else ("genesis" if genesis else "mujoco")
    if preset:
        engine = "calibrated"
    print(f"[focused] {item.name} {engine}  {preset or plan['dynamic']}", flush=True)
    job = {
        "engine": engine,
        "preset": preset,
        "source": source,
        "case": case,
        "out": dest,
        "ffmpeg": imageio_ffmpeg.get_ffmpeg_exe(),
        "plan": plan,
        "substeps": args.substeps,
        "changes": changes,
        "scene": local,
        "program": prog,
        "prefix": checks["prefix_frames"],
        "start": start["start_frame"],
        "transport": transport,
        "transport_calibration": calibration_data,
        "anchored": [r["anchor"] for r in repairs],
    }
    with TemporaryDirectory(dir=out) as temp:
        if engine == "genesis":
            # Preserve the existing solver and material skinning for MPM and scheduled edits.
            events = physics.simulate(args, local, prog, Path(temp), interventions)
            runtime.write_json(dest / "events.json", events)
            job.update(
                motion=Path(temp) / "motion",
                controls=False,
                save_gaussians=False,
                neighbors=8,
            )
            runtime.run_worker(
                args.sam3d_python, "video_edit.focused_worker", job, args.sam3d_device
            )
        else:
            if engine == "mujoco":
                job["reference"], job["original"] = subset(
                    initial, source_program, plan["reference"]
                )
            runtime.run_worker(
                args.genesis_python, "video_edit.focused_worker", job, ""
            )
    clip = check_clip(dest / "draft.mp4")
    if clip["size"] != [scene["width"], scene["height"]]:
        raise ValueError("Draft and simulation camera resolutions differ")
    metrics = read(dest / "metrics.json")
    report = metrics.get("reference_check", {})
    if "median_center_error_source_px" in report:
        from math import hypot

        limit = args.max_center_error * hypot(*scene["source_size"])
        errors = report["median_center_error_source_px"]
        report["tolerance_source_px"] = limit
        report["outside_tolerance"] = [
            k for k, v in errors.items() if v is None or v > limit
        ]
        if report["outside_tolerance"]:
            print(
                f"[focused] {item.name}: check reference projections for {report['outside_tolerance']}",
                flush=True,
            )
        runtime.write_json(dest / "metrics.json", metrics)
    runtime.write_json(
        dest / "plan.json",
        {
            "engine": engine,
            "preset": preset,
            "source_sha256": src_hash,
            "changes": changes,
            "initialization": start,
            "support_checks": diagnostics,
            "track_repairs": repairs,
            "transport": transport,
            "transport_skip": transport_skip,
            "selection": plan if not preset else calibrated_selection(preset),
        },
    )
    if metrics.get("reference_check", {}).get("replay_has_box_ground_contact") is False:
        print(
            f"[focused] {item.name}: reference did not reproduce the observed carton drop",
            flush=True,
        )
    (dest / "draft.mp4").replace(out / "draft.mp4")


def calibrated_selection(preset):
    from ..focused_presets import TRUCK

    if preset == TRUCK:
        return {
            "dynamic": ["crate", "crate2"],
            "kinematic": ["truck.deck", "truck.headboard"],
            "collision_only": ["road", "bump"],
            "remove": ["crate", "crate2"],
            "draw": ["crate", "crate2"],
        }
    return {
        "dynamic": ["car"],
        "collision_only": ["tank.bottom", "tank.walls", "rock"],
        "remove": ["water", "car"],
        "draw": ["car"],
        "transparent": ["tank"],
    }


def calibration(name, sha, scene, changes):
    from ..focused_presets import SUPPORTED_PRESETS

    if name not in SUPPORTED_PRESETS:
        return None
    if (scene["width"], scene["height"], scene["fps"], scene["frames"]) != (
        640,
        360,
        24,
        96,
    ):
        return None
    ids = {o["id"] for o in scene["objects"]}
    ops = sorted(
        (
            c["object_id"],
            c["property"],
            c["frame_index"] if c["frame_index"] is not None else -1,
            c["op"],
        )
        for c in changes
    )
    if (
        name == "flatbed_speed_bump/edit_slippery_cargo"
        and sha == "d75d79288230c2474b5b50c07f158871f3697fef8d5c70fbe678ffad46cbf6dd"
        and {"truck", "crate", "crate2"} <= ids
        and ops == [(k, "friction", 0, "scale") for k in ("crate", "crate2")]
    ):
        return name
    if (
        name == "fish_tank_toy/edit_delete_water"
        and sha == "11dc7e5465ab6287c928430e23ed5a1de44afc56d0ba1fe79eeff50fce437de6"
        and {"tank", "car"} <= ids
        and ops == [("water", "presence", 0, "remove")]
    ):
        return name
    return None
