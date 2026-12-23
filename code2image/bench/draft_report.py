"""Per-scene averages and within-scene rank correlations for paired drafts."""

import csv
from itertools import combinations, product
from math import isfinite
from pathlib import Path
from statistics import correlation, fmean

from ..runtime import write_json


RATINGS = ("motion", "appearance", "quality", "draft_preference")
RANK_METRICS = (*RATINGS, "cost_seconds", "flow_gain")
METRICS = (*RANK_METRICS, "flow_loss")


def _spearman(x, y):
    if any(None in v or len(set(v)) < 2 for v in (x, y)):
        return None

    def ranks(values):
        # Average the positions of tied modes. Each scene has just a few modes.
        return [sum(b < a for b in values) + (values.count(a) + 1) / 2 for a in values]

    return correlation(ranks(x), ranks(y))


def summarize(out: Path, plan: dict, rows: list[dict]) -> dict:
    """Keep incomplete rows in the CSV and count coverage separately per metric."""
    families = {task["id"]: task["family"] for task in plan["tasks"]}
    modes, seeds = plan["modes"], plan["seeds"]
    keys = list(product(families, modes, seeds))
    if not keys or len(set(keys)) != len(keys) or len(families) != len(plan["tasks"]):
        raise ValueError("Expected a nonempty draft plan with unique scenes, modes and seeds")
    lookup = {(r["scene"], r["mode"], r["seed"]): r for r in rows}
    if len(lookup) != len(rows) or lookup.keys() - set(keys):
        raise ValueError("Duplicate row or scene, mode and seed outside the draft plan")

    status = dict(missing=0, generated=0, scored=0)
    records = []
    for scene, mode, seed in keys:
        key = scene, mode, seed
        row = lookup.setdefault(key, dict(scene=scene, mode=mode, seed=seed, status="missing"))
        if row["status"] not in status:
            raise ValueError(f"Invalid status for {key}")
        status[row["status"]] += 1
        for metric in METRICS:
            value = row.get(metric)
            if value is not None and (not isfinite(value) or (metric in RATINGS and not 0 <= value <= 1)):
                raise ValueError(f"Invalid {metric} for {key}")
        records.append(dict(row, family=families[scene]))

    means, by_mode = {}, {}
    for mode in modes:
        by_mode[mode] = {}
        for metric in METRICS:
            complete = []
            observed = 0
            for scene in families:
                values = [lookup[scene, mode, seed].get(metric) for seed in seeds]
                observed += len(values) - values.count(None)
                # An incomplete seed set excludes just this metric for this scene and mode.
                if None not in values:
                    means[scene, mode, metric] = fmean(values)
                    complete.append(means[scene, mode, metric])
            planned = len(families) * len(seeds)
            by_mode[mode][metric] = dict(observed=observed, planned=planned,
                                         coverage=observed / planned, complete_scenes=len(complete),
                                         mean=fmean(complete) if complete else None)

    spearman = {}
    for a, b in combinations(RANK_METRICS, 2):
        valid = []
        for scene in families:
            rho = _spearman([means.get((scene, mode, a)) for mode in modes],
                            [means.get((scene, mode, b)) for mode in modes])
            if rho is not None:
                valid.append(rho)
        spearman[f"{a}_vs_{b}"] = dict(valid_scenes=len(valid), mean=fmean(valid) if valid else None)

    summary = dict(planned=len(keys), status=status, modes=by_mode, spearman=spearman)
    out.mkdir(exist_ok=True, parents=True)
    fields = ["scene", "family", "mode", "seed", "status", *METRICS]
    fields += sorted({k for row in records for k in row} - set(fields))
    with (out / "scores.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    write_json(out / "summary.json", summary)
    return summary
