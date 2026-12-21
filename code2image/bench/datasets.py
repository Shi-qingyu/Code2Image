"""Official T2V prompts and their evaluation-only annotations.

Keep generation text separate from the rubric. For PhyWorldBench one scenario
has three prompt IDs and remains one sampling unit for paired statistics.
"""

import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from .experiment import captions


WORLD_URL = "https://raw.githubusercontent.com/g-jing/phy-world-bench/main/"
WORLD_FILE = "prompts-with-standard-and-index.json"
GEN_URL = "https://raw.githubusercontent.com/OpenGVLab/PhyGenBench/main/PhyGenBench/"
GEN_ANNOTATIONS = {
    "explicit_prompts.json": "explicit_caption",
    "single_question.json": "singleimage_question",
    "multi_question.json": "multiimage_question",
    "video_question.json": "video_question",
}
VARIANTS = {"event": "Prompt", "physics": "Physics", "detailed": "Detailed"}
PILOT = {"Collisions", "Friction and Sliding", "Gravity and Free Fall", "Tension and Compression"}
SUBSETS = {
    "videophy": ("all", "solid", "rigid8"),
    "phyworldbench": ("all", "pilot28"),
    "phygenbench": ("all", "mechanics"),
}


def _json(path, url=None):
    if path.is_file() or url is None:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    with urlopen(url, timeout=90) as response:
        raw = response.read()
    result = json.loads(raw.decode("utf-8-sig"))
    # Do not expose a partially downloaded or malformed document to another run.
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        part = Path(tmp) / path.name
        part.write_bytes(raw)
        part.replace(path)
    return result


def _companion(folder, cache, url, filename):
    local = folder / filename
    if local.is_file():
        return _json(local)
    return _json(cache / filename, url + filename)


def _videophy(data, cache, subset):
    filename = "videophy_test_public.csv"
    if data is None:
        data = cache / filename
        previous = Path("outputs") / filename
        if not data.exists() and previous.is_file():
            data = previous
    elif data.is_dir():
        data = (data / filename).resolve(strict=True)
    for row in captions(data, "test" if subset == "all" else subset):
        key = f"vp{row['id']:03d}"
        yield dict(id=key, scenario=key, caption=row["caption"], category=row["category"],
                   subcategory=row["category"], rubric={})


def _world_prompts(data, cache):
    # The authors' evaluation JSON includes all prompt variants, their original
    # IDs and the standards missing from the Hugging Face parquet.
    if data is None:
        return _json(cache / WORLD_FILE, WORLD_URL + WORLD_FILE), None
    if data.is_dir():
        if (data / WORLD_FILE).is_file():
            data = data / WORLD_FILE
        elif (data / "prompt_index_to_prompt.json").is_file():
            data = data / "prompt_index_to_prompt.json"
        else:
            files = [*data.glob("*.parquet"), *data.glob("data/*.parquet")]
            if len(files) != 1:
                raise ValueError(f"Expected {WORLD_FILE} or one PhyWorldBench parquet in {data}")
            data = files[0]
    if data.suffix.lower() == ".parquet":
        try:
            import pyarrow.parquet as pq
        except ImportError as exc:
            raise RuntimeError("Reading --data parquet requires pyarrow. "
                               f"Alternatively supply {WORLD_FILE} or omit --data.") from exc
        prompts = {}
        for row in pq.read_table(data).to_pylist():
            for key in VARIANTS.values():
                index = row[key + "_index"]
                if index in prompts:
                    raise ValueError(f"Duplicate PhyWorldBench prompt {index} in {data}")
                prompts[index] = row[key]
    else:
        prompts = _json(data)
        if isinstance(prompts, dict) and any(isinstance(v, dict) for v in prompts.values()):
            return prompts, None
    standards = _companion(data.parent, cache, WORLD_URL, WORLD_FILE)
    return standards, prompts


def _entries(group):
    # Some sections in the authors' reader allow a further grouping of lists.
    if isinstance(group, list):
        yield from group
    else:
        for child in group.values():
            yield from _entries(child)


def _strings(value, index, field):
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list) or not value or not all(isinstance(x, str) and x.strip() for x in value):
        raise ValueError(f"PhyWorldBench {index} {field}: expected nonempty text or a list of texts")
    return value


def _world_rubric(row):
    index = row["Prompt_index"]
    basic = row["Basic_Standards"]
    standards = row.get("Key_Standards")
    # The release wraps some lists in a single-key object, including
    # 045-1 (standards) and 226-1 (remaining_standards).
    if isinstance(standards, dict):
        if set(standards) == {"standards"}:
            standards = standards["standards"]
        elif set(standards) == {"remaining_standards"}:
            standards = standards["remaining_standards"]
        else:
            raise ValueError(f"PhyWorldBench {index} Key_Standards: unexpected keys {list(standards)}")
    return dict(objects=_strings(basic.get("Objects"), index, "Basic_Standards.Objects"),
                event=basic["Event"], standards=_strings(standards, index, "Key_Standards"))


def _phyworldbench(data, cache, subset, variant):
    if variant not in (*VARIANTS, "all"):
        raise ValueError(f"Unknown PhyWorldBench prompt variant {variant!r}")
    sections, prompts = _world_prompts(data, cache)
    for category, groups in sections.items():
        for subcategory, group in groups.items():
            if subset == "pilot28" and subcategory not in PILOT:
                continue
            for row in _entries(group):
                rubric = _world_rubric(row)
                scenario = row["Prompt_index"].split("-")[0]
                for suffix, (name, key) in enumerate(VARIANTS.items(), 1):
                    if variant not in (name, "all"):
                        continue
                    index = row[key + "_index"]
                    if not re.fullmatch(r"[0-9]{3}", scenario) or index != f"{scenario}-{suffix}":
                        raise ValueError(f"Invalid PhyWorldBench index {index!r} for {key}")
                    caption = row[key] if prompts is None else prompts[index]
                    if caption.split() != row[key].split():
                        raise ValueError(f"PhyWorldBench caption and standards disagree for {index}")
                    yield dict(id=index, scenario=scenario, variant=name, caption=caption,
                               category=category, subcategory=subcategory, rubric=rubric)


def _phygenbench(data, cache, subset):
    if data is None:
        data = cache / "prompts.json"
        prompts = _json(data, GEN_URL + data.name)
    else:
        if data.is_dir():
            if not (data / "prompts.json").is_file() and (data / "PhyGenBench").is_dir():
                data = data / "PhyGenBench"
            data = data / "prompts.json"
        prompts = _json(data)
    stages = {key: _companion(data.parent, cache, GEN_URL, file)
              for file, key in GEN_ANNOTATIONS.items()}
    if any(len(rows) != len(prompts) for rows in stages.values()):
        raise ValueError("PhyGenBench needs matching prompts.json, explicit_prompts.json "
                         "and three *_question.json files")
    # Official video numbers are one-based in the unfiltered prompts.json.
    for i, row in enumerate(prompts):
        category = row["main_category"]
        if subset == "mechanics" and category != "Force":
            continue
        name = f"pg{i + 1:03d}"
        rubric = {"physical_laws": row["physical_laws"]}
        for field, rows in stages.items():
            questions = rows[i]
            if row["caption"].split() != questions["caption"].split():
                raise ValueError(f"PhyGenBench {field} caption mismatch for {name}")
            rubric[field] = questions[field]
        yield dict(id=name, scenario=name, caption=row["caption"], category=category,
                   subcategory=row["sub_category"], rubric=rubric)


def tasks(benchmark: str, data: Path | None, cache: Path, subset: str, variant: str) -> list[dict]:
    """Read a release from disk or cache its prompt and grading files on demand."""
    if benchmark not in SUBSETS or subset not in SUBSETS[benchmark]:
        raise ValueError(f"Unsupported benchmark/subset: {benchmark}/{subset}")
    if data is not None:
        data = Path(data).expanduser().resolve(strict=True)
    cache = Path(cache).expanduser()
    if benchmark == "videophy":
        source = _videophy(data, cache, subset)
    elif benchmark == "phyworldbench":
        source = _phyworldbench(data, cache / benchmark, subset, variant)
    else:
        source = _phygenbench(data, cache / benchmark, subset)
    try:
        rows = list(source)
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f"Invalid {benchmark} prompts or grading data: {exc}") from exc
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError(f"{benchmark}: empty selection or duplicate prompt IDs")
    if data is None:
        counts = {"phyworldbench": 28 if subset == "pilot28" else 350,
                  "phygenbench": 40 if subset == "mechanics" else 160}
        if variant == "all":
            counts["phyworldbench"] *= len(VARIANTS)
        if benchmark in counts and len(rows) != counts[benchmark]:
            raise ValueError(f"Unexpected {benchmark} release size: {len(rows)} prompts")
    return rows
