"""Read per-video results produced separately by the benchmark authors' tools."""

import json
from pathlib import Path
import sys


def _world(path, task):
    answer = json.loads(path.read_text("utf-8"))["response"]
    if isinstance(answer, str):
        answer = json.loads(answer[answer.index("{"):answer.rindex("}") + 1])
    keys = [f"Standard_{i + 1}" for i in range(len(task["rubric"]["standards"]))]
    if not keys or any(answer[k] not in ("Yes", "No") for k in ["Objects", "Event", *keys]):
        raise ValueError("Expected Yes/No answers for all annotated criteria")
    sa = int(answer["Objects"] == answer["Event"] == "Yes")
    pc = int(all(answer[key] == "Yes" for key in keys))
    return dict(SA=sa, PC=pc, Joint=sa * pc)


def _gen(path, task, loaded):
    # overall.py writes the whole release in prompts.json order. Never renumber
    # videos for a filtered subset. Derive the model name from the output keys.
    if path not in loaded:
        loaded[path] = json.loads(path.read_text("utf-8"))
    row = loaded[path][int(task["id"].removeprefix("pg")) - 1]
    if row["caption"].split() != task["caption"].split():
        raise ValueError(f"Caption mismatch for {task['id']}")
    model, = [k.removesuffix("_average") for k in row if k.endswith("_average")]
    fields = dict(PC=f"{model}_average", Closed=f"{model}_closed", Open=f"{model}_open",
                  Key="single", OrderGPT="multi_gpt", OrderLLaVA="multi_llava",
                  NaturalGPT="video_gpt", NaturalIntern="video_intern")
    return {metric: float(row[name]) / 3 for metric, name in fields.items()}


def attach(root: Path, spec: dict, items: list[dict]):
    """Expose upstream scores without touching any local judgments."""
    by_id = {task["id"]: task for task in spec["tasks"]}
    loaded = {}
    dirs = {}
    for row in items:
        folder = root / row["arm"] / str(row["seed"])
        task = by_id[row["id"]]
        if spec["benchmark"] == "phyworldbench":
            if folder not in dirs:
                files = {}
                for path in (folder / "results").glob("*_automatic_result_*.json"):
                    key = path.stem.rsplit("_automatic_result_", 1)[1]
                    if key in files:
                        raise ValueError(f"Multiple judgments for {key} in {folder}/results")
                    files[key] = path
                dirs[folder] = files
            path = dirs[folder].get(row["id"], folder / "results" / f"missing-{row['id']}.json")
        else:
            path = folder / "results.json"
        row.update(result=str(path), imported=None)
        if not path.is_file():
            continue
        try:
            row["imported"] = (_world(path, task) if spec["benchmark"] == "phyworldbench"
                               else _gen(path, task, loaded))
        except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
            print(f"Invalid upstream score for {row['id']} in {path}: {exc}", file=sys.stderr)
