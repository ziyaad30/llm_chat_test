"""Still-image flow-matching objective for Sulphur 2 video-side training.
Read TODO.md and dev_notes.md before changing this module.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class ImageDiffusionBatch:
    noisy_tokens: torch.Tensor
    velocity_targets: torch.Tensor
    timesteps: torch.Tensor
    sigmas: torch.Tensor


def prepare_image_diffusion_batch(
    clean_tokens: torch.Tensor,
    sigmas: torch.Tensor,
    *,
    noise: torch.Tensor | None = None,
) -> ImageDiffusionBatch:
    """Create LTX flow-matching inputs for unconditioned still-image tokens.

    clean_tokens: [B, T, 128], already patchifier-input latent tokens.
    sigmas: [B], sampled by the configured LTX timestep sampler, in [0, 1].
    The whole still image is generated: there is no first-frame condition mask.
    """
    if clean_tokens.ndim != 3 or clean_tokens.shape[-1] != 128:
        raise ValueError("clean_tokens_must_have_shape_[B,T,128]")
    if not clean_tokens.is_floating_point() or not bool(torch.isfinite(clean_tokens).all().item()):
        raise ValueError("clean_tokens_must_be_finite_floating_point")
    batch_size = clean_tokens.shape[0]
    if sigmas.ndim != 1 or sigmas.shape[0] != batch_size:
        raise ValueError("sigmas_must_have_shape_[B]")
    sigmas = sigmas.to(device=clean_tokens.device, dtype=torch.float32)
    if not bool(torch.isfinite(sigmas).all().item()) or bool(((sigmas < 0) | (sigmas > 1)).any().item()):
        raise ValueError("sigmas_must_be_finite_and_in_[0,1]")
    if noise is None:
        noise = torch.randn_like(clean_tokens)
    elif noise.shape != clean_tokens.shape or noise.device != clean_tokens.device:
        raise ValueError("noise_must_match_clean_tokens_shape_and_device")
    elif not noise.is_floating_point() or not bool(torch.isfinite(noise).all().item()):
        raise ValueError("noise_must_be_finite_floating_point")

    sigma_view = sigmas.to(dtype=clean_tokens.dtype).view(batch_size, 1, 1)
    noisy = (1.0 - sigma_view) * clean_tokens + sigma_view * noise
    # Conditional flow-matching velocity for the linear path from data to noise.
    targets = noise - clean_tokens
    # LTX trainer maps continuous sigma to the model's 0..1000 timestep scale.
    timesteps = torch.round(sigmas * 1000.0).long()
    return ImageDiffusionBatch(
        noisy_tokens=noisy,
        velocity_targets=targets,
        timesteps=timesteps,
        sigmas=sigmas,
    )


def image_velocity_loss(prediction: torch.Tensor, batch: ImageDiffusionBatch) -> torch.Tensor:
    """Unweighted full-image velocity MSE; all image tokens contribute to loss."""
    if prediction.shape != batch.velocity_targets.shape:
        raise ValueError("prediction_shape_must_match_velocity_targets")
    if prediction.device != batch.velocity_targets.device:
        raise ValueError("prediction_and_targets_must_share_device")
    if not prediction.is_floating_point() or not bool(torch.isfinite(prediction).all().item()):
        raise ValueError("prediction_must_be_finite_floating_point")
    # Accumulate loss in FP32 even when transformer compute uses FP16.
    return (prediction.float() - batch.velocity_targets.float()).square().mean()


def recover_clean_tokens(
    noisy_tokens: torch.Tensor, predicted_velocity: torch.Tensor, sigmas: torch.Tensor
) -> torch.Tensor:
    """Match the inference sampler's x0 = x_sigma - sigma * velocity convention."""
    if noisy_tokens.shape != predicted_velocity.shape or noisy_tokens.ndim != 3:
        raise ValueError("noisy_and_velocity_shapes_must_match_[B,T,128]")
    if sigmas.ndim != 1 or sigmas.shape[0] != noisy_tokens.shape[0]:
        raise ValueError("sigmas_must_have_shape_[B]")
    sigma_view = sigmas.to(device=noisy_tokens.device, dtype=noisy_tokens.dtype).view(-1, 1, 1)
    return noisy_tokens - sigma_view * predicted_velocity
