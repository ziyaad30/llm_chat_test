"""One still-image flow-matching optimizer step over streamed video blocks.
Read TODO.md and dev_notes.md before changing this module.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import torch

from trainer.adaln_timestep import compute_video_adaln
from trainer.timestep_samplers import ShiftedLogitNormalTimestepSampler
from trainer.video_diffusion_objective import image_velocity_loss, prepare_image_diffusion_batch
from trainer.video_input import image_latent_to_video_tokens, image_position_bounds, project_video_tokens
from trainer.video_output_head import GGUFVideoOutputHead
from trainer.video_streaming import StreamingVideoLoRABank


@dataclass(frozen=True)
class ImageTrainingStepResult:
    loss: float
    sigma: float
    timestep: int
    token_count: int
    forward_seconds: float
    backward_seconds: float
    optimizer_seconds: float


def run_still_image_training_step(
    *,
    gguf_path: str | Path,
    image_latent: torch.Tensor,
    projected_text_context: torch.Tensor,
    bank: StreamingVideoLoRABank,
    optimizer: torch.optim.Optimizer,
    output_head: GGUFVideoOutputHead,
    sampler: ShiftedLogitNormalTimestepSampler | None = None,
    device: torch.device | str = "cuda",
    fps: float = 24.0,
    block_ids: Iterable[int] | None = None,
    noise: torch.Tensor | None = None,
    progress_callback: Callable | None = None,
    zero_grad: bool = True,
    optimizer_step: bool = True,
    loss_scale: float = 1.0,
) -> ImageTrainingStepResult:
    """Train video-side LoRA from one cached still-image latent.

    projected_text_context must already be the exact [B,K,4096] context consumed
    by attn2 (Gemma/connector/caption projection are upstream and frozen).
    Frozen video AdaLN modulation and output embedding are computed from the
    exact sampled sigma using the real GGUF tensors. Audio is intentionally absent.
    """
    target = torch.device(device)
    if not torch.isfinite(torch.tensor(float(loss_scale))) or float(loss_scale) <= 0.0:
        raise ValueError("loss_scale_must_be_finite_and_positive")
    if target.type != "cuda":
        raise ValueError("training_step_requires_cuda_device")
    if image_latent.shape[0] != 1:
        raise ValueError("single_image_training_step_requires_batch_size_one")
    clean_tokens = image_latent_to_video_tokens(image_latent).to(
        device=target, dtype=bank.compute_dtype
    )
    if projected_text_context.ndim != 3 or projected_text_context.shape[0] != 1 or projected_text_context.shape[-1] != 4096:
        raise ValueError("projected_text_context_must_have_shape_[1,K,4096]")
    context = projected_text_context.to(device=target, dtype=bank.compute_dtype)
    active_sampler = sampler or ShiftedLogitNormalTimestepSampler()
    sigmas = active_sampler.sample_for(clean_tokens)
    modulation, output_embedding, adaln_info = compute_video_adaln(
        gguf_path, float(sigmas.item()), device=target,
        compute_dtype=bank.compute_dtype,
    )
    # compute_video_adaln is inference-only. Its outputs are consumed by
    # checkpointed/autograd-tracked operations below, so clone them while
    # inference mode is explicitly disabled to create ordinary tensors.
    with torch.inference_mode(False):
        modulation = modulation.clone()
        output_embedding = output_embedding.clone()
    if torch.is_inference(modulation) or torch.is_inference(output_embedding):
        raise RuntimeError("adaln_outputs_must_be_autograd_safe_tensors")
    if progress_callback is not None:
        progress_callback(
            "adaln_complete", sigma=float(sigmas.item()),
            timestep=adaln_info["timestep"],
            timestep_scale_multiplier=adaln_info["timestep_scale_multiplier"],
        )
    batch = prepare_image_diffusion_batch(clean_tokens, sigmas, noise=noise)
    positions = image_position_bounds(image_latent, fps=fps, device=target)
    hidden, patch_metadata = project_video_tokens(
        gguf_path, batch.noisy_tokens, device=target, compute_dtype=bank.compute_dtype
    )
    if progress_callback is not None:
        progress_callback("patchify_complete", token_count=int(hidden.shape[1]),
                          weight=patch_metadata["weight_name"])
    if zero_grad:
        optimizer.zero_grad(set_to_none=True)

    started = time.perf_counter()
    prediction_hidden = bank(
        hidden, context, modulation, positions, block_ids=block_ids
    )
    prediction = output_head(prediction_hidden, output_embedding)
    loss = image_velocity_loss(prediction, batch)
    if not bool(torch.isfinite(loss).item()):
        raise RuntimeError("training_loss_non_finite")
    forward_seconds = time.perf_counter() - started

    # Forward-only temporaries can now be reclaimed before checkpointed
    # blocks are reconstructed in reverse order for backward.
    bank.trim_before_backward()
    backward_started = time.perf_counter()
    bank.begin_backward_recompute()
    (loss * float(loss_scale)).backward()
    backward_seconds = time.perf_counter() - backward_started

    optimizer_seconds = 0.0
    if optimizer_step:
        optimizer_started = time.perf_counter()
        optimizer.step()
        optimizer_seconds = time.perf_counter() - optimizer_started

    return ImageTrainingStepResult(
        loss=float(loss.detach().item()),
        sigma=float(sigmas.item()),
        timestep=int(batch.timesteps.item()),
        token_count=int(clean_tokens.shape[1]),
        forward_seconds=forward_seconds,
        backward_seconds=backward_seconds,
        optimizer_seconds=optimizer_seconds,
    )
