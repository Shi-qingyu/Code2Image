import json
from unittest.mock import Mock

import imageio_ffmpeg
import numpy as np
import pytest

from code2image.bench import phycove_pe as pe
from code2image.video import video_writer


def _clip(path, brightness, count=96):
    with video_writer(path, 128, 72, 24) as write:
        for i in range(count):
            write(np.full((72, 128, 3), brightness + i, np.uint8))
    return path


def _model():
    processor, network = Mock(), Mock()
    processor.apply_chat_template.return_value.to.return_value = {"input_ids": np.arange(7)[None]}
    network.generate.return_value = np.arange(12)[None]
    processor.batch_decode.return_value = [
        '```json\n{"scene":" A red ball. ", "motion":"It falls."}\n```']
    return processor, network, "cuda"


def test_aligned_frames_and_greedy_generation(tmp_path):
    source = _clip(tmp_path / "source.mp4", 10)
    draft = _clip(tmp_path / "draft.mp4", 140)
    loaded = _model()
    result = pe.enhance(loaded, imageio_ffmpeg.get_ffmpeg_exe(), source, draft,
                        "Double the mass from frame 1.", 3)
    assert result == dict(scene="A red ball.", motion="It falls.", indices=[0, 48, 95],
                          usage=dict(input_tokens=7, output_tokens=5))
    processor, network, _ = loaded
    request = processor.apply_chat_template.call_args
    assert request.kwargs["enable_thinking"] is False
    assert network.generate.call_args.kwargs["do_sample"] is False
    assert processor.batch_decode.call_args.args[0].tolist() == [[7, 8, 9, 10, 11]]
    system, user = request.args[0]
    assert "Follow the draft" in system["content"]
    content = user["content"]
    assert content[-1]["text"].endswith("Double the mass from frame 1.")
    assert "Source, frame 49 at 2.000 s" in content[4]["text"]
    assert "Edited motion draft, frame 49 at 2.000 s" in content[6]["text"]
    values = [np.asarray(item["image"]).mean() for item in content if item["type"] == "image"]
    assert values == pytest.approx([10, 140, 58, 188, 105, 235], abs=3)


def test_worker_reuses_model_and_saves_source_only_prompts(monkeypatch, tmp_path):
    loaded = _model()
    load = Mock(return_value=loaded)
    monkeypatch.setattr(pe.vlm_worker, "load_local", load)
    source = _clip(tmp_path / "source.mp4", 40)
    folder = tmp_path / "prompts"
    items = [dict(source=str(source), draft=None, instruction=f"Scale the mass by {n}.",
                  signature={"mass": n}, output=str(folder / f"{n}.json")) for n in (2, 3)]
    pe.run(dict(model="Qwen3.8-27B", ffmpeg=imageio_ffmpeg.get_ffmpeg_exe(), samples=2, items=items))
    load.assert_called_once_with("Qwen3.8-27B")
    assert loaded[1].generate.call_count == 2
    system, user = loaded[0].apply_chat_template.call_args.args[0]
    assert "Infer the target motion" in system["content"]
    assert len([s for s in user["content"] if s["type"] == "image"]) == 2
    assert "draft" not in str(user["content"]).lower()
    for n in (2, 3):
        result = json.loads((folder / f"{n}.json").read_text("utf-8"))
        assert result["signature"] == {"mass": n}
        assert result["indices"] == [0, 95]


def test_reject_truncated_draft_before_generation(tmp_path):
    loaded = _model()
    source = _clip(tmp_path / "source.mp4", 10)
    draft = _clip(tmp_path / "draft.mp4", 80, count=95)
    with pytest.raises(ValueError, match="Expected 96 frames"):
        pe.enhance(loaded, imageio_ffmpeg.get_ffmpeg_exe(), source, draft, "Remove the ball.", 3)
    loaded[1].generate.assert_not_called()


@pytest.mark.parametrize("value", ["", "   ", None, 1, "<Video 1>", "[Shot 2]", "summary: foo"])
def test_reject_invalid_pe_fields(value):
    with pytest.raises(ValueError):
        pe.validate_text({"scene": "Tabletop.", "motion": value})
