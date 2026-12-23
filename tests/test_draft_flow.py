import json
from pathlib import Path

import numpy as np
import pytest

from code2image.bench import draft_flow


TARGET = Path("target.mp4")
DRAFTS = {"flat": Path("flat.mp4"), "static": Path("static.mp4")}
Z0 = np.array([[0.25, 0.5], [1.0, -1.0]], dtype=np.float32)


class AnalyticBackend:
    model_id = "unit-test"
    convention = "flow"

    def __init__(self):
        self.encodes = 0
        self.calls = []

    def encode_target(self, target):
        assert target == TARGET
        self.encodes += 1
        return Z0.copy()

    def predict(self, z_t, *, timestep, prompt, draft, seed):
        assert prompt == "paired"
        self.calls.append((seed, timestep, draft, z_t.copy()))
        # Analytic velocity along the known straight line through z_t.
        velocity = (z_t - Z0) / timestep
        z_t.fill(np.nan)  # An in-place operation must not affect the next arm.
        if draft == DRAFTS["static"]:
            return velocity + seed * timestep
        if draft is None:
            return velocity + 2
        return velocity


def test_shared_state_and_paired_gains():
    backend = draft_flow.load_backend(f"{__name__}:AnalyticBackend")
    result = draft_flow.evaluate(backend, TARGET, "paired", DRAFTS, [1, 3], [0.25, 0.5])
    assert backend.encodes == 1 and len(backend.calls) == 8
    assert len(result["samples"]) == 4
    for i, sample in enumerate(result["samples"]):
        seed, sigma = sample["seed"], sample["sigma"]
        noise = np.random.default_rng(seed).standard_normal(Z0.shape, dtype=np.float32)
        for j, draft in enumerate(DRAFTS.values()):
            s, t, path, latent = backend.calls[2 * i + j]
            assert (s, t, path) == (seed, sigma, draft)
            np.testing.assert_array_equal(latent, (1 - sigma) * Z0 + sigma * noise)
        assert sample["scores"]["flat"]["gain"] == pytest.approx((seed * sigma) ** 2)
    assert result["summary"]["static"]["gain"] == 0
    assert result["summary"]["flat"]["loss"] < 1e-12
    assert result["summary"]["flat"]["gain"] == pytest.approx(0.78125)
    assert [s["scores"]["flat"]["gain"] for s in result["by_sigma"]] == pytest.approx([0.3125, 1.25])
    json.dumps(result, allow_nan=False)


def test_native_h3_raw_velocity_and_reversed_clock():
    class H3Backend(AnalyticBackend):
        convention = "h3"

        def predict(self, z_t, *, timestep, **kwargs):
            assert timestep == 0.75
            return (Z0 - z_t) / (1.0 - timestep)

    result = draft_flow.evaluate(H3Backend(), TARGET, "paired", DRAFTS, [1], [.25], None)
    assert result["by_sigma"][0]["timestep"] == 0.75
    assert result["summary"]["flat"]["loss"] < 1e-12
    assert result["summary"]["flat"]["gain"] is None


def test_unconditioned_requires_same_checkpoint_opt_in():
    backend = AnalyticBackend()
    args = (backend, TARGET, "paired", DRAFTS, [1], [.5], "unconditioned")
    with pytest.raises(ValueError, match="same-checkpoint"):
        draft_flow.evaluate(*args)
    assert backend.encodes == 0
    backend.supports_unconditioned = True
    result = draft_flow.evaluate(*args)
    assert result["summary"]["flat"]["gain"] == pytest.approx(4)
    assert backend.calls[-1][2] is None


@pytest.mark.parametrize("kwargs", [
    {"seeds": []}, {"seeds": [1, 1]}, {"seeds": [-1]}, {"seeds": [True]},
    {"sigmas": []}, {"sigmas": [0.5, 0.5]}, {"sigmas": [float("nan")]}, {"sigmas": [1.1]},
    {"drafts": {"flat": DRAFTS["flat"]}}, {"drafts": dict(DRAFTS, unconditioned=TARGET)},
])
def test_invalid_pairing_rejected_before_encoding(kwargs):
    backend = AnalyticBackend()
    opts = dict(drafts=DRAFTS, seeds=[0], sigmas=[.5])
    with pytest.raises(ValueError):
        draft_flow.evaluate(backend, TARGET, "paired", **(opts | kwargs))
    assert backend.encodes == 0


@pytest.mark.parametrize("bad", [np.ones((1, 2)), np.full((2, 2), np.nan), np.ones((2, 2), int)])
def test_invalid_prediction_cannot_broadcast_or_pollute_scores(bad):
    backend = AnalyticBackend()
    backend.predict = lambda *args, **kwargs: bad
    with pytest.raises(ValueError, match="prediction for flat"):
        draft_flow.evaluate(backend, TARGET, "paired", DRAFTS, [1], [.5])
