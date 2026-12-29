"""Single numerical fit using the same search and compiler as reviewed runs."""

from tempfile import TemporaryDirectory
from pathlib import Path

from ..runtime import write_json
from . import inverse
from .cache import read
from .physics import serialize_program


def fit(args, source, out, simulate, render):
    scene = read(source / "scene.json")
    raw = dict(physics=(source / "source_candidate.phys").read_text("utf-8"),
               fit_spec=read(source / "fit_spec.json"))
    program, spec = inverse._decode(raw, scene, read(source / "scene_plan.json"))
    attempts = out / "attempts" / "round_00"
    attempts.mkdir(parents=True)
    with TemporaryDirectory(dir=out) as tmp:
        fitted, updated, result, _, _ = inverse._search(
            args, source, scene, program, spec, Path(tmp), attempts, simulate, render)
    result.update(history=[], selected_round=0, passed=None)
    write_json(out / "fit.json", result)
    write_json(out / "fitted_scene.json", fitted)
    write_json(out / "replay_review.json", dict(decision="skipped", passed=None,
                                                numeric_passed=result["metrics"]["passed"]))
    write_json(out / "program.json", updated)
    (out / "physics.phys").write_text(serialize_program(updated), "utf-8")
