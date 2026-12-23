"""Paired teacher-forced video flow losses on one independently rendered target.

An offline backend owns model-specific encoding, reference conditioning, and
frozen forward passes. A video-generation HTTP response cannot supply velocities.
"""

from importlib import import_module
from pathlib import Path
from typing import Literal, Protocol

import numpy as np


class Backend(Protocol):
    """One frozen checkpoint for the entire comparison.

    Keep target encoding deterministic and return floating arrays with just
    the target video latent rows in the same layout for both calls. Exclude
    reference, audio and padding rows. Cache any prepared reference data by
    path. Use the seed to pair any auxiliary randomness (e.g., audio noise).

    For "flow", predict epsilon - z0 at timestep sigma. For "h3", return
    raw SGLang video velocity (z0 - epsilon) at model time 1 - sigma.
    Set supports_unconditioned = True only after verifying that draft=None
    removes conditioning without changing checkpoint, prompt or target.
    """

    model_id: str
    convention: Literal["flow", "h3"]

    def encode_target(self, target: Path) -> np.ndarray: ...

    def predict(self, z_t: np.ndarray, *, timestep: float, prompt: str,
                draft: Path | None, seed: int) -> np.ndarray: ...


def load_backend(spec: str) -> Backend:
    """Load a trusted local plugin specified as module:zero_argument_factory."""
    module, sep, factory = spec.partition(":")
    if not sep or not module or not factory.isidentifier():
        raise ValueError("Expected a flow backend specified as module:factory")
    return getattr(import_module(module), factory)()


def _latent(value, label, shape=None):
    if not isinstance(value, np.ndarray) or value.dtype.kind != "f" or not value.size or not value.ndim:
        raise ValueError(f"{label} must be a nonempty floating-point latent array")
    if shape is not None and value.shape != shape:
        raise ValueError(f"{label} shape {value.shape} does not match target {shape}")
    value = value.astype(np.float32, copy=False)
    if not np.isfinite(value).all():
        raise ValueError(f"{label} contains non-finite values")
    return value


def _scores(losses, baseline):
    return {name: dict(loss=loss, gain=None if baseline is None else losses[baseline] - loss)
            for name, loss in losses.items()}


def evaluate(backend: Backend, target: Path, prompt: str, drafts: dict[str, Path],
             seeds: list[int], sigmas: list[float], baseline: str | None = "static") -> dict:
    """Score the same z_sigma for every condition, with equal seed and sigma weights.

    A named baseline must be among the drafts. "unconditioned" additionally
    requires an explicit opt-in by the backend. None gives losses without gains.
    Positive gain means a lower MSE than the selected baseline.
    """
    model_id, convention = backend.model_id, backend.convention
    if not isinstance(model_id, str) or not model_id.strip() or convention not in ("flow", "h3"):
        raise ValueError("Require a model_id and a 'flow' or 'h3' velocity convention")
    if not seeds or any(type(s) is not int or s < 0 for s in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("Expected distinct nonnegative integer seeds")
    if (not sigmas or any(type(s) not in (int, float) or not 0 <= s <= 1 for s in sigmas)
            or len(set(sigmas)) != len(sigmas)):
        raise ValueError("Expected distinct noise sigmas in [0, 1]")
    if not drafts or "unconditioned" in drafts or any(path is None for path in drafts.values()):
        raise ValueError("Provide named draft paths, reserving 'unconditioned' for the null condition")
    conditions = dict(drafts)
    if baseline == "unconditioned":
        if getattr(backend, "supports_unconditioned", False) is not True:
            raise ValueError("Backend has no verified same-checkpoint unconditioned mode")
        conditions[baseline] = None
    elif baseline is not None and baseline not in conditions:
        raise ValueError(f"Missing baseline draft {baseline!r}")

    # Snapshot the target before a backend can reuse its transfer buffer.
    z0 = _latent(backend.encode_target(target), "target").copy()
    times = [1.0 - sigma if convention == "h3" else sigma for sigma in sigmas]
    samples = []
    for seed in seeds:
        # One noise direction per seed, shared even across noise levels.
        noise = np.random.default_rng(seed).standard_normal(z0.shape, dtype=np.float32)
        velocity = z0 - noise if convention == "h3" else noise - z0
        for sigma, timestep in zip(sigmas, times):
            z_t = (1.0 - sigma) * z0 + sigma * noise
            losses = {}
            for name, draft in conditions.items():
                # Isolate in-place tensor operations in individual backends.
                pred = backend.predict(z_t.copy(), timestep=timestep, prompt=prompt,
                                       draft=draft, seed=seed)
                pred = _latent(pred, f"prediction for {name}", z0.shape)
                error = np.subtract(pred, velocity, dtype=np.float64)
                losses[name] = float(np.mean(np.square(error, out=error)))
            samples.append(dict(seed=seed, sigma=sigma, scores=_scores(losses, baseline)))

    def average(rows):
        return _scores({name: float(np.mean([row["scores"][name]["loss"] for row in rows]))
                        for name in conditions}, baseline)

    by_sigma = [dict(sigma=sigma, timestep=timestep,
                     scores=average([row for row in samples if row["sigma"] == sigma]))
                for sigma, timestep in zip(sigmas, times)]
    return dict(model_id=model_id, convention=convention, baseline=baseline, seeds=seeds,
                sigmas=sigmas, latent_shape=list(z0.shape), summary=average(samples),
                by_sigma=by_sigma, samples=samples)
