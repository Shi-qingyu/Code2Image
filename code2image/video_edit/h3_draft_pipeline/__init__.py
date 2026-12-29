"""SGLang external model package, loaded only in the local draft-init service."""

from importlib.metadata import version
import os
from pathlib import Path

import torch
from sglang.multimodal_gen.registry import register_pipeline
from sglang.multimodal_gen.runtime.pipelines.minimax_h3_pipeline import MiniMaxH3Pipeline
from sglang.multimodal_gen.runtime.pipelines_core.stages.base import PipelineStage
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3 import (
    MiniMaxH3DecodingStage, MiniMaxH3DenoisingStage, MiniMaxH3LatentPreparationStage,
    MiniMaxH3TimestepPreparationStage, MiniMaxH3VisualEncodingStage,
    constants, reference_encoding, resolved_plan,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.stages.replica_broadcast import (
    minimax_h3_replica_broadcast_extra, minimax_h3_replica_ctx,
)

from ...runtime import write_json
from ..cache import digest, read
from ..h3_draft import PIPELINE, SGLANG_VERSION, initialize, pad_frames


if version("sglang") != SGLANG_VERSION:
    raise RuntimeError(f"{PIPELINE} requires sglang=={SGLANG_VERSION}")

# The driver supplies a private, per-server allowlist. Never take a filesystem
# path for reading a draft or writing a receipt directly from an HTTP request.
SESSION = Path(os.environ["CODE2IMAGE_H3_SESSION"])
JOBS = read(SESSION / "jobs.json")
DRAFT = "code2video_draft_rows"


def job_for(batch):
    spec = batch.extra.get("diffusers_kwargs", {}).get("code2video_draft_init")
    if not isinstance(spec, dict) or JOBS.get(spec.get("id")) != spec:
        raise ValueError("Missing or unregistered draft initialization request")
    return JOBS[spec["id"]]


class DraftVisualStage(MiniMaxH3VisualEncodingStage):
    deduplicated_extra_output_keys = MiniMaxH3VisualEncodingStage.deduplicated_extra_output_keys + (DRAFT,)

    def _encode_reference_video(self, batch, plan):
        # Run in the native VAE residency, dtype and replica error-handling context.
        super()._encode_reference_video(batch, plan)
        if batch.is_warmup:
            return
        spec = job_for(batch)
        path = Path(spec["path"])
        if digest(path) != spec["draft_sha256"]:
            raise ValueError("Published draft changed after scheduling")
        shape = plan.shape
        count, width, height = (int(shape[key]) for key in ("frame_count", "width", "height"))
        frames = reference_encoding.minimax_h3_decode_reference_video_frames(
            str(path), target_width=width, target_height=height, target_frame_count=count,
            fps=float(shape["fps"]), share_across_replicas=bool(self.video_vae.parallel_tiling))
        if len(frames) != 96 or shape["fps"] != 24:
            raise ValueError("Expected a 96-frame PhyCoVE draft at 24 fps")
        rows, t, h, w = reference_encoding.minimax_h3_encode_reference_video_rows(
            self.video_vae, pad_frames(frames, count), self.vae_arch_config)
        if (t, h, w) != (int(shape["video_latent_t"]), height // 16, width // 16):
            raise ValueError(f"Draft latent {(t, h, w)} does not match H3 target {shape}")
        batch.extra[DRAFT] = rows

    def _forward(self, batch, server_args):
        result = super()._forward(batch, server_args)
        # With parallel tiling every rank has the rows. Otherwise only replica
        # rank zero ran the VAE, and the parent only broadcast the source rows.
        if not batch.is_warmup and not self.video_vae.parallel_tiling:
            minimax_h3_replica_broadcast_extra(batch, DRAFT)
        return result


class DraftInitStage(PipelineStage):
    def forward(self, batch, server_args):
        if batch.is_warmup:
            return batch
        spec = job_for(batch)
        plan = resolved_plan.minimax_h3_plan_from_batch(batch)
        if (plan.task != "ref2va" or len(plan.materials) != 1
                or plan.materials[0].material_chain != "video.reference_preserve"
                or getattr(batch, "rollout", False)):
            raise ValueError("Draft initialization requires a single Ref2VA source video")
        state_key = constants.MINIMAX_H3_DENOISE_STATE_EXTRA_KEY
        grid_key = constants.MINIMAX_H3_SIGMAS_EXTRA_KEY
        state, grids, k = initialize(batch.extra[state_key], batch.extra[grid_key],
                                     batch.extra.pop(DRAFT), spec["strength"],
                                     schedule=spec.get("schedule", "nearest"))
        batch.extra[state_key], batch.extra[grid_key] = state, grids
        MiniMaxH3LatentPreparationStage._publish_native_latent_state(batch)
        MiniMaxH3TimestepPreparationStage._publish_native_timestep_state(batch)

        if minimax_h3_replica_ctx()[1] == 0:
            steps = len(grids["video"]) - 1
            receipt = dict(spec, pipeline=PIPELINE, sglang=SGLANG_VERSION, seed=plan.seed,
                           start_index=k, full_steps=k + steps, denoise_steps=steps,
                           video_sigma=grids["video"][0], audio_sigma=grids["audio"][0],
                           target_frames=plan.shape["frame_count"], draft_frames=96,
                           padding="repeat_last", audio="zero_latent_prior_no_audio_decode")
            write_json(SESSION / (spec["id"] + ".json"), receipt)
        return batch


class SilentVideoStage(MiniMaxH3DecodingStage):
    def _decode_replica_audio(self, audio_latent, server_args):
        # H3's HTTP adapter requires a stereo AAC track, even for silent video.
        # Supply silence for transport and drop this track before publication.
        rate = server_args.pipeline_config.output_audio_sample_rate
        samples = round(audio_latent.shape[-1] * rate / 40)  # H3 has 40 audio latents/s
        return torch.zeros((2, 1, samples), dtype=torch.float32, device="cpu"), rate


class Code2VideoDraftH3Pipeline(MiniMaxH3Pipeline):
    pipeline_name = PIPELINE

    def add_stage(self, stage, stage_name=None):
        # Preserve H3's component/stage names and the upstream order. A separate
        # init stage keeps request-specific latents out of timestep deduplication.
        name = stage_name or type(stage).__name__
        if isinstance(stage, MiniMaxH3VisualEncodingStage):
            stage = DraftVisualStage(stage.video_vae, stage.vae_arch_config)
        elif isinstance(stage, MiniMaxH3TimestepPreparationStage):
            if stage.dmd_denoising_steps is not None or stage._pdd_config is not None:
                raise ValueError("Draft initialization requires the standard Ref2VA schedule")
        elif isinstance(stage, MiniMaxH3DenoisingStage):
            super().add_stage(DraftInitStage())
        elif isinstance(stage, MiniMaxH3DecodingStage):
            stage = SilentVideoStage(stage.video_vae, stage.audio_vae)
        return super().add_stage(stage, name)


register_pipeline(Code2VideoDraftH3Pipeline,
                  sampling_param_cls=MiniMaxH3Pipeline.sampling_params_cls,
                  pipeline_config_cls=MiniMaxH3Pipeline.pipeline_config_cls)
