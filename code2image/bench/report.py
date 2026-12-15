"""Run VideoCon-Physics and compare arms on matched prompts, averaging seeds first."""

from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path

import numpy as np

from ..pipeline import write_json
from .videophy import evaluate


def summarize(spec, results):
    arms = ["draft", *spec["arms"]]
    expected = {arm: ([None] if arm == "draft" else spec["seeds"]) for arm in arms}
    by_key = {(r["id"], r["arm"], r["seed"]): [r["pc"], r["sa"]] for r in results}
    if len(by_key) != len(results):
        raise ValueError("duplicate VideoPhy results")
    per_prompt = {}
    for arm in arms:
        # Require the complete paired set. Never score only successful generations.
        values = np.array([[by_key[t["id"], arm, s] for s in expected[arm]]
                           for t in spec["tasks"]], dtype=float)
        mean = 100 * values.mean(axis=1)
        per_prompt[arm] = np.column_stack((mean, mean.mean(axis=1)))
    metrics = ("PC", "SA", "Avg")

    def record(x):
        return dict(zip(metrics, map(float, x)))

    scores = {arm: record(values.mean(axis=0)) for arm, values in per_prompt.items()}
    n = len(spec["tasks"])
    draws = np.random.default_rng(42).integers(0, n, size=(5000, n))
    contrasts = [("guided", "h3"), ("draft", "h3")]
    if "static" in arms:
        contrasts.append(("guided", "static"))
    deltas = {}
    for a, b in contrasts:
        diff = per_prompt[a] - per_prompt[b]
        ci = None
        if n > 1:
            lo, hi = np.percentile(diff[draws].mean(axis=1), (2.5, 97.5), axis=0)
            ci = {"lower": record(lo), "upper": record(hi)}
        deltas[f"{a} - {b}"] = {"points": record(diff.mean(axis=0)), "paired_bootstrap_95": ci,
                                 "pc_wins": int((diff[:, 0] > 0).sum()),
                                 "pc_ties": int((diff[:, 0] == 0).sum())}
    return {"benchmark": spec["benchmark"], "subset": spec["subset"], "prompts": n,
            "seeds": spec["seeds"], "videos": len(results), "scores": scores, "deltas": deltas}


def score(args, spec, rows):
    for row in rows:
        if not Path(row["video"]).is_file():
            raise FileNotFoundError(f"missing {row['video']}. Resume the infer stage first")
    devices = args.devices[:len(rows)]

    def one_gpu(rank):
        shard = rows[rank::len(devices)]
        scores = evaluate(shard, args.videophy_repo, args.checkpoint,
                          args.judge_python, devices[rank], args.batch_size)
        return [dict(row, **result) for row, result in zip(shard, scores, strict=True)]

    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        results = [r for group in pool.map(one_gpu, range(len(devices))) for r in group]
    results.sort(key=lambda r: (r["id"], r["arm"], r["seed"]))
    report = summarize(spec, results)
    with (args.out / "scores.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    write_json(args.out / "summary.json", report)
    print(f"VideoPhy-1 {spec['subset']} / {report['prompts']} prompts")
    print(f"{'arm':<20} {'PC':>8} {'SA':>8} {'Avg':>8}")
    for name, scores in report["scores"].items():
        print(f"{name:<20} {scores['PC']:8.2f} {scores['SA']:8.2f} {scores['Avg']:8.2f}")
    for name, diff in report["deltas"].items():
        ci = diff["paired_bootstrap_95"]
        interval = f" (95% CI {ci['lower']['PC']:+.2f} to {ci['upper']['PC']:+.2f})" if ci else ""
        print(f"{name}: PC {diff['points']['PC']:+.2f}{interval}, SA {diff['points']['SA']:+.2f}")
