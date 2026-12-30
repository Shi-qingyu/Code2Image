"""At most one initial proposal and three corrections, followed by one final simulation."""

import json
import math

import numpy as np

from ..runtime import write_json
from .binding import bind_visual_asset
from .planner import catalog
from .simulation import compile_plan, removal_frames, run_simulation, verify_simulation


def _fallback(assets, grounding):
    # A zero-DOF baseline after every proposed model failed to compile/execute.
    targets = [o["id"] for o in grounding.get("objects", []) if "target" in o.get("roles", [])]
    name = next((k for k in targets if k in assets), next(iter(assets)))
    return dict(objects=[dict(object_id=name, visual_asset=assets[name],
                              physical_proxy={"type": "fixed"}, binding="rigid")],
                unresolved=["No executable candidate. Fixed baseline does not perform the edit."])


def _preview(raw, geometry, scene, grounding):
    frames, fps = scene["frames"], scene["fps"]
    plan = compile_plan(raw, catalog(geometry), (frames-1)/fps, fps=fps)
    # Fail fast on unusable visual bindings, without resampling the visual cloud.
    for row in plan["objects"]:
        name = row.get("clone_from", row["object_id"])
        geometry.cloud(name)
        if row["physical_proxy"]["type"] == "elastic_beam":
            geometry.call("estimate_dimensions", name)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        motions, metrics = run_simulation(plan, frames, fps)
        issues = verify_simulation(plan, motions, metrics, fps, grounding)
    summary = {name: {k: v for k, v in m.items() if k != "energy_j"} for name, m in metrics.items()}
    json.dumps(summary, allow_nan=False)
    return plan, issues, summary


def select_model(planner, geometry, scene, grounding, max_corrections):
    if type(max_corrections) is not int or not 0 <= max_corrections <= 3:
        raise ValueError("At most three corrections are allowed")
    attempts = []
    best, selected = None, None
    for i in range(max_corrections + 1):
        record = dict(round=i, executable=False)
        try:
            raw = planner.propose(attempts[-1] if attempts else None)
            json.dumps(raw, allow_nan=False)
            record["proposal"] = raw
            plan, issues, metrics = _preview(raw, geometry, scene, grounding)
            record.update(executable=True, issues=issues, metrics=metrics)
            # Avoid an invalid numerical or geometric result if a sounder trial ran.
            score = (sum(e["category"] != "instruction" for e in issues), len(issues), -i)
            if best is None or score < best:
                best, selected = score, (i, plan)
        except StopIteration:
            break  # replay exhausted
        except (ValueError, TypeError, KeyError, IndexError, AttributeError, ArithmeticError,
                RuntimeError, RecursionError, OSError, np.linalg.LinAlgError) as exc:
            detail = "Unable to read local asset" if isinstance(exc, OSError) else str(exc)[:400]
            record.update(issues=[dict(category="invalid_model", detail=detail)])
        attempts.append(record)
        if not record["issues"]:
            break

    if selected is None:
        selected = (None, _fallback(catalog(geometry), grounding))
    index, plan = selected
    trace = dict(max_corrections=max_corrections, corrections=max(0, len(attempts)-1),
                 selected_round=index, fallback=index is None, attempts=attempts)
    return plan, trace


def run(planner, geometry, scene, grounding, *, instruction, max_corrections=3, render_video=False,
        source_colors=False):
    out = geometry.out
    if not catalog(geometry):
        raise ValueError("No registered assets available for physical abstraction")
    grounding = dict(grounding, instruction=instruction)
    print("[mspr] planning", flush=True)
    plan, trace = select_model(planner, geometry, scene, grounding, max_corrections)
    trace.update(instruction=instruction, planner=type(planner).__name__)
    if hasattr(planner, "calls"):
        trace["gpt_calls"] = planner.calls
    write_json(out / "trace.json", trace)
    write_json(out / "model.json", plan)

    # Never gate the final solve on a passing preview. No further model calls.
    print("[mspr] simulation", flush=True)
    motions, metrics = run_simulation(plan, scene["frames"], scene["fps"])
    issues = verify_simulation(plan, motions, metrics, scene["fps"], grounding)
    report = dict(status="fallback" if trace["fallback"] else "unverified" if issues else "checks_passed",
                  issues=issues, metrics=metrics, frames=scene["frames"], fps=scene["fps"],
                  corrections=trace["corrections"], selected_round=trace["selected_round"],
                  semantic_correctness="not_certified", bindings={})
    write_json(out / "simulation.json", report)
    print("[mspr] binding", flush=True)
    removed = removal_frames(plan)
    # An observed prefix followed by absence needs masks, not a reposed asset.
    visible = [s for s in plan["objects"] if s["object_id"] not in removed]
    bindings = bind_visual_asset(dict(objects=visible), geometry, source_colors=source_colors)
    for name, frame in removed.items():
        report["bindings"][name] = dict(source_before_removal=True, remove_frame=frame, gaussians=0)
    starts = {s["object_id"]: math.ceil(s["physical_proxy"].get("time", 0) * scene["fps"])
              for s in visible}
    for i, (name, binding) in enumerate(bindings.items()):
        filename = f"binding_{i:03d}.npz"
        binding.save(out / filename, motions[name])
        report["bindings"][name] = dict(file=filename, motion_shape=list(motions[name].shape),
                                         gaussians=len(binding.weights), visual_scale=binding.scale,
                                         start_frame=starts[name], projected_colors=binding.projected_colors)
    write_json(out / "simulation.json", report)
    if render_video:
        from .render import render

        print("[mspr] render", flush=True)
        redraw = [row["object_id"] for row in plan["objects"] if "clone_from" not in row]
        frames = ([b.pose(motions[k][i]) for k, b in bindings.items() if i >= starts[k]]
                  for i in range(scene["frames"]))
        report["render"] = render(geometry.source, out, scene, redraw, frames, starts=starts, removals=removed)
        write_json(out / "simulation.json", report)
    return report
