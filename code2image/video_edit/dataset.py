"""Scheduler-only PhyCoVE reader. Neither workers nor GPT receive manifest rows."""

from dataclasses import dataclass
import json
from pathlib import Path
import re

from .cache import digest, signature


PILOT = ("ball_box_rebound/edit_fast_initial_velocity",
         "ball_box_rebound/edit_remove_football_at_2s")


@dataclass(frozen=True)
class Case:
    scene: str
    case_id: str
    source: Path
    instruction: str

    @property
    def name(self):
        return f"{self.scene}/{self.case_id}"


def _identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", value):
        raise ValueError(f"Unsafe PhyCoVE identifier: {value!r}")
    return value


def custom(source: Path, instructions: list[str]) -> list[Case]:
    """Stable, anonymous case paths even when the order of instructions changes."""
    texts = [s.strip() for s in instructions]
    if not all(texts) or not texts or len(set(texts)) != len(texts):
        raise ValueError("Provide distinct, nonempty instructions")
    scene = "clip_" + digest(source)[:16]
    return [Case(scene, "edit_" + signature(text)[:16], source, text) for text in texts]


def select(data: Path, split: str, names=None) -> tuple[list[Case], dict]:
    if split not in ("simulation", "real"):
        raise ValueError(f"Unknown split {split!r}")
    root = data if split == "simulation" else data / "real"
    manifest = json.loads((root / "benchmark_manifest.json").read_text("utf-8"))
    # Use the source table as the authority for media, never follow an edit's
    # target, ground truth, comparison or metadata links.
    sources = {}
    for row in manifest["sources"]:
        scene = _identifier(row["scene"])
        path = Path(row["video"])
        if scene in sources or path.is_absolute() or ".." in path.parts:
            raise ValueError(f"Duplicate scene or invalid video path for {scene}")
        sources[scene] = root / path
    edits = {}
    for row in manifest["edits"]:
        name = f'{_identifier(row["scene"])}/{_identifier(row["case_id"])}'
        if name in edits:
            raise ValueError(f"Duplicate edit {name}")
        edits[name] = row
    if names is None:
        names = PILOT if split == "simulation" else ("cup_two_bottle_collision/edit_remove_right_bottle",)
    if not names or len(set(names)) != len(names):
        raise ValueError("Choose distinct PhyCoVE cases")
    result = []
    for name in names:
        if name not in edits:
            raise ValueError(f"Unknown {split} case {name!r}")
        edit = edits[name]
        scene = edit["scene"]
        source = sources[scene]
        if "source_video" in edit and root / edit["source_video"] != source:
            raise ValueError(f"Inconsistent source for {name}")
        instruction = edit["prompts"]["quantitative"]["en"]
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError(f"Missing quantitative English instruction for {name}")
        result.append(Case(scene, edit["case_id"], source, instruction.strip()))
    return result, dict(sources=len(sources), edits=len(edits))
