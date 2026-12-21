import json

import pytest

from code2image.bench.datasets import tasks


def _load(tmp_path, standards):
    row = {
        "Prompt_index": "045-1",
        "Prompt": "A box slides on the floor.",
        "Basic_Standards": {"Objects": ["a box", "the floor"], "Event": "sliding"},
        "Key_Standards": standards,
    }
    path = tmp_path / "world.json"
    path.write_text(json.dumps({"Forces": {"Friction and Sliding": [row]}}), encoding="utf-8")
    return tasks("phyworldbench", path, tmp_path, "pilot28", "event")


@pytest.mark.parametrize("wrapper", [None, "standards", "remaining_standards"])
def test_world_rubric_preserves_order(tmp_path, wrapper):
    texts = ["The box slows down.", "The box stops."]
    task, = _load(tmp_path, {wrapper: texts} if wrapper else texts)
    assert task["id"] == "045-1"
    assert task["rubric"]["standards"] == texts


@pytest.mark.parametrize("bad", [{"standards": []}, {"remaining_standards": [""]}, {"other": ["x"]}])
def test_bad_world_rubric_identifies_prompt(tmp_path, bad):
    with pytest.raises(ValueError, match="045-1 Key_Standards"):
        _load(tmp_path, bad)
