"""Paired prompt-level scores with explicit coverage of the frozen generation plan."""

import csv
import json
from pathlib import Path

import numpy as np

from ..runtime import write_json


def read_score(row):
    if row is None:
        return "missing_row", {}
    video = Path(row["video"])
    if not video.is_file() or not video.stat().st_size:
        return "missing_video", {}
    try:
        result = Path(row["result"])
        if result.stat().st_mtime_ns < video.stat().st_mtime_ns:
            return "stale_result", {}
        if "imported" in row:
            scores = row["imported"]
        else:
            scores = json.loads(result.read_text(encoding="utf-8"))["scores"]
    except FileNotFoundError:
        return "missing_result", {}
    except (ValueError, KeyError, TypeError):
        return "invalid_result", {}
    if not isinstance(scores, dict) or "PC" not in scores or any(
            type(v) not in (float, int) or not 0 <= v <= 1 for v in scores.values()):
        return "invalid_result", {}
    return "scored", {k: 100.0 * v for k, v in scores.items()}


def _collect(spec, rows):
    lookup = {(r["id"], r["arm"], r["seed"]): r for r in rows}
    if len(lookup) != len(rows):
        raise ValueError("Duplicate prompt, arm and seed in benchmark rows")
    metrics = None
    records = []
    for task in spec["tasks"]:
        for arm in spec["arms"]:
            for seed in spec["seeds"]:
                row = lookup.pop((task["id"], arm, seed), None)
                status, scores = read_score(row)
                if scores:
                    if metrics is None:
                        metrics = list(scores)
                    elif set(scores) != set(metrics):
                        raise ValueError(f"Inconsistent metrics in {row['result']}: expected {metrics}")
                records.append(dict(id=task["id"], caption=task["caption"], category=task["category"],
                                    subcategory=task.get("subcategory", ""), scenario=task.get("scenario"),
                                    variant=task.get("variant", ""),
                                    arm=arm, seed=seed, status=status, video=(row or {}).get("video"),
                                    result=(row or {}).get("result"), **scores))
    if lookup:
        raise ValueError(f"Row outside the benchmark plan: {next(iter(lookup))}")
    return records, metrics or ["PC"]


def _bootstrap(diff, scenarios):
    # Keep all prompt variants of a scenario together. The denominator changes
    # across draws when scenarios have different numbers of matched variants.
    groups, indices, sizes = np.unique(scenarios, return_inverse=True, return_counts=True)
    if len(groups) < 2:
        return None
    sums = np.zeros((len(groups), diff.shape[1]))
    np.add.at(sums, indices, diff)
    rng = np.random.default_rng(42)
    draws = []
    for _ in range(20):
        sample = rng.integers(len(groups), size=(250, len(groups)))
        draws.append(sums[sample].sum(axis=1) / sizes[sample].sum(axis=1, keepdims=True))
    return np.percentile(np.concatenate(draws), (2.5, 97.5), axis=0)


def _group(arms, metrics, scenarios, statuses, values):
    def points(vector):
        return {k: float(v) if np.isfinite(v) else None for k, v in zip(metrics, vector)}

    def mean(array):
        return points(array.mean(axis=0)) if len(array) else dict.fromkeys(metrics)

    coverage, scores, adjusted, deltas = {}, {}, {}, {}
    # A missing seed propagates NaN to the entire prompt for that arm.
    per_prompt = values.mean(axis=2)
    complete = np.isfinite(per_prompt).all(axis=-1)
    for i, arm in enumerate(arms):
        status = statuses[:, i]
        expected = status.size
        missing = int(np.isin(status, ["missing_row", "missing_video"]).sum())
        scored = int((status == "scored").sum())
        coverage[arm] = dict(
            expected=expected, videos=expected - missing, missing_videos=missing, scored=scored,
            missing_rows=int((status == "missing_row").sum()),
            missing_results=int((status == "missing_result").sum()),
            stale_results=int((status == "stale_result").sum()),
            invalid_results=int((status == "invalid_result").sum()),
            video_coverage_pct=100 * (expected - missing) / expected,
            score_yield_pct=100 * scored / expected,
            complete_prompts=int(complete[:, i].sum()),
            incomplete_prompts=int((~complete[:, i]).sum()))
        scores[arm] = mean(per_prompt[complete[:, i], i])
        adjusted[arm] = points(np.nan_to_num(values[:, i]).mean(axis=(0, 1)))
    comparisons = [("guided", arm) for arm in arms if arm != "guided" and "guided" in arms]
    if "enhanced" in arms and "h3" in arms:
        comparisons.append(("enhanced", "h3"))
    for method, arm in comparisons:
        i, j = arms.index(arm), arms.index(method)
        paired = complete[:, i] & complete[:, j]
        treatment, baseline = per_prompt[paired, j], per_prompt[paired, i]
        diff = treatment - baseline
        pc = diff[:, metrics.index("PC")]
        ci = _bootstrap(diff, scenarios[paired])
        deltas[f"{method} - {arm}"] = dict(
            matched_prompts=len(pc), excluded_prompts=len(paired) - len(pc),
            scenarios=len(set(scenarios[paired])), treatment=mean(treatment), baseline=mean(baseline),
            points=mean(diff), pc_wins=int((pc > 1e-10).sum()), pc_losses=int((pc < -1e-10).sum()),
            pc_ties=int((abs(pc) <= 1e-10).sum()),
            paired_bootstrap_95=None if ci is None else dict(lower=points(ci[0]), upper=points(ci[1])))
    return dict(prompts=len(scenarios), scenarios=len(set(scenarios)), coverage=coverage,
                scores=scores, missing_as_zero=adjusted, deltas=deltas)


def summarize(out: Path, spec: dict, rows: list[dict]):
    records, metrics = _collect(spec, rows)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "scores.csv").open("w", encoding="utf-8", newline="") as stream:
        fields = ["id", "caption", "category", "subcategory", "scenario", "variant", "arm", "seed",
                  "status", "video", "result", *metrics]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)

    tasks, arms, seeds = spec["tasks"], spec["arms"], spec["seeds"]
    shape = (len(tasks), len(arms), len(seeds))
    statuses = np.array([r["status"] for r in records]).reshape(shape)
    values = np.array([[r.get(m, np.nan) for m in metrics] for r in records]).reshape(*shape, -1)
    scenarios = np.array([t.get("scenario") or t["id"] for t in tasks])
    report = dict(benchmark=spec["benchmark"], judge=spec["judge"], arms=arms, seeds=seeds,
                  units="0-100 points. Scores require all seeds. missing_as_zero assigns 0 to every "
                        "unscored generation. Paired intervals use 5000 scenario resamples (seed 42).",
                  **_group(arms, metrics, scenarios, statuses, values))
    for field in ("category", "subcategory", "variant"):
        if not any(t.get(field) for t in tasks):
            continue
        groups = np.array([t.get(field, "") for t in tasks])
        report["by_" + field] = {}
        for label in sorted(set(groups.tolist())):
            use = groups == label
            report["by_" + field][label] = _group(arms, metrics, scenarios[use], statuses[use], values[use])
    write_json(out / "summary.json", report)

    print(f"{spec['benchmark']}  {len(tasks)} prompts × {len(seeds)} seeds  (0–100)")
    print(f"{'arm':<12}{'videos':>12}{'scored':>12}{'complete':>12}" + "".join(f"{m:>10}" for m in metrics))
    for arm, c in report["coverage"].items():
        videos, scored = (f"{c[k]}/{c['expected']}" for k in ("videos", "scored"))
        print(f"{arm:<12}{videos:>12}{scored:>12}{c['complete_prompts']:>12}" +
              "".join(f"{v:10.2f}" if v is not None else "        --" for v in report["scores"][arm].values()))
    for name, pair in report["deltas"].items():
        pc, ci = pair["points"]["PC"], pair["paired_bootstrap_95"]
        label = f"{pc:+.2f}" if pc is not None else "--"
        if ci:
            label += f" 95% CI [{ci['lower']['PC']:+.2f}, {ci['upper']['PC']:+.2f}]"
        print(f"{name}  n={pair['matched_prompts']}  PC {label}")
    return report


def comparison_table(path, summaries):
    """Put each matched comparison on one line, keeping datasets separate."""
    fields = ["benchmark", "judge", "comparison", "metric", "planned_prompts",
              "matched_prompts", "matched_scenarios", "treatment", "baseline",
              "delta", "ci95_lower", "ci95_upper"]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for report in summaries:
            for label, pair in report["deltas"].items():
                ci = pair["paired_bootstrap_95"]
                for metric, delta in pair["points"].items():
                    writer.writerow(dict(
                        benchmark=report["benchmark"], judge=report["judge"],
                        comparison=label, metric=metric, planned_prompts=report["prompts"],
                        matched_prompts=pair["matched_prompts"], matched_scenarios=pair["scenarios"],
                        treatment=pair["treatment"][metric], baseline=pair["baseline"][metric],
                        delta=delta, ci95_lower=ci["lower"][metric] if ci else None,
                        ci95_upper=ci["upper"][metric] if ci else None))
