import numpy as np
import pytest

torch = pytest.importorskip("torch")

from code2image.video_edit.h3_draft import initialize, pad_frames


@pytest.fixture
def inputs():
    state = {
        "initial_video_rows": torch.tensor([[2.0, -1.0], [0.5, 3.0]]),
        "initial_audio_rows": torch.tensor([[3.0, -2.0, 1.0], [0.0, 1.0, -4.0]]),
    }
    sigmas = {
        "video": [1.0, 0.98, 0.94, 0.80, 0.59, 0.25, 0.0],
        "audio": [1.0, 0.86, 0.72, 0.50, 0.23, 0.08, 0.0],
    }
    draft = torch.tensor([[1.0, 4.0], [-0.5, 2.0]])
    return state, sigmas, draft


def test_initialize_uses_actual_video_sigma_and_matching_audio_step(inputs):
    state, sigmas, draft = inputs
    original_state = {key: rows.clone() for key, rows in state.items()}
    original_sigmas = {key: values.copy() for key, values in sigmas.items()}
    original_draft = draft.clone()

    new_state, new_sigmas, k = initialize(state, sigmas, draft, 0.61)

    assert k == 4
    assert new_sigmas["video"] == [0.59, 0.25, 0.0]
    assert new_sigmas["audio"] == [0.23, 0.08, 0.0]
    torch.testing.assert_close(
        new_state["initial_video_rows"],
        0.41 * original_draft + 0.59 * original_state["initial_video_rows"],
    )
    torch.testing.assert_close(
        new_state["initial_audio_rows"], 0.23 * original_state["initial_audio_rows"]
    )
    assert sigmas == original_sigmas
    assert torch.equal(draft, original_draft)
    for key, rows in original_state.items():
        assert torch.equal(state[key], rows)


@pytest.mark.parametrize(("strength", "expected_k"), [(0.999, 1), (0.001, 5)])
def test_initialize_excludes_both_schedule_endpoints(inputs, strength, expected_k):
    state, sigmas, draft = inputs
    _, remaining, k = initialize(state, sigmas, draft, strength)
    assert k == expected_k
    for key in ("video", "audio"):
        assert remaining[key] == sigmas[key][expected_k:]


@pytest.mark.parametrize("strength", [-0.1, 0.0, 1.0, 1.1, float("nan"), float("inf")])
def test_initialize_rejects_invalid_strength(inputs, strength):
    with pytest.raises(ValueError):
        initialize(*inputs, strength)


@pytest.mark.parametrize(
    ("video", "audio"),
    [
        ([1.0, 0.0], [1.0, 0.0]),
        ([1.0, 0.5, 0.0], [1.0, 0.7, 0.3, 0.0]),
        ([0.9, 0.5, 0.0], [1.0, 0.5, 0.0]),
        ([1.0, 0.5, 0.0], [1.0, 0.5, 0.1]),
        ([1.0, 0.5, 0.5, 0.0], [1.0, 0.7, 0.3, 0.0]),
        ([1.0, 0.7, 0.3, 0.0], [1.0, 0.3, 0.7, 0.0]),
    ],
)
def test_initialize_rejects_invalid_schedules(inputs, video, audio):
    state, _, draft = inputs
    with pytest.raises(ValueError):
        initialize(state, {"video": video, "audio": audio}, draft, 0.5)


@pytest.mark.parametrize("shape", [(1, 2), (2, 3), (4,), (1, 2, 2)])
def test_initialize_rejects_mismatched_draft_rows(inputs, shape):
    state, sigmas, _ = inputs
    with pytest.raises(ValueError):
        initialize(state, sigmas, torch.zeros(shape), 0.5)


@pytest.mark.parametrize("key", ["initial_video_rows", "initial_audio_rows"])
def test_initialize_requires_two_dimensional_noise(inputs, key):
    state, sigmas, draft = inputs
    state[key] = state[key].flatten()
    if key == "initial_video_rows":
        draft = draft.flatten()
    with pytest.raises(ValueError):
        initialize(state, sigmas, draft, 0.5)


@pytest.mark.parametrize("count", [3, 6])
def test_pad_frames_keeps_each_original_frame_and_repeats_only_the_last(count):
    frames = np.arange(3 * 2 * 4 * 3, dtype=np.uint8).reshape(3, 2, 4, 3)
    expected = frames[[0, 1, 2] + [2] * (count - 3)]
    result = pad_frames(frames, count)
    assert result.dtype == np.uint8
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("length", [0, 4])
def test_pad_frames_rejects_empty_or_overlong_video(length):
    with pytest.raises(ValueError):
        pad_frames(np.zeros((length, 2, 4, 3), dtype=np.uint8), 3)
