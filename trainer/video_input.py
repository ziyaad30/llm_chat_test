"""Still-image latent packing and frozen Sulphur video patchifier. Read TODO.md/dev_notes.md first."""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F

from trainer.gguf import GGUFLinearStore
from trainer.video_attention import make_video_position_grid


VIDEO_LATENT_CHANNELS = 128
VIDEO_HIDDEN_WIDTH = 4096
SPATIAL_COMPRESSION = 32


def validate_image_latent(latent: torch.Tensor) -> tuple[int, int]:
    """Validate cached single-image VAE latent [1,128,1,H/32,W/32]."""
    if not isinstance(latent, torch.Tensor):
        raise TypeError("image_latent_must_be_a_torch_tensor")
    if latent.ndim != 5 or latent.shape[0] != 1 or latent.shape[1] != VIDEO_LATENT_CHANNELS or latent.shape[2] != 1:
        raise ValueError("image_latent_must_have_shape_[1,128,1,H/32,W/32]")
    height, width = int(latent.shape[-2]), int(latent.shape[-1])
    if height < 1 or width < 1:
        raise ValueError("image_latent_spatial_dimensions_must_be_positive")
    if not latent.is_floating_point() or not bool(torch.isfinite(latent).all().item()):
        raise ValueError("image_latent_must_be_finite_floating_point")
    return height, width


def image_latent_to_video_tokens(latent: torch.Tensor) -> torch.Tensor:
    """Pack channel-first single-image latent into patchifier order [1,H*W,128]."""
    height, width = validate_image_latent(latent)
    return latent.permute(0, 2, 3, 4, 1).reshape(1, height * width, VIDEO_LATENT_CHANNELS).contiguous()


def image_position_bounds(
    latent: torch.Tensor, *, fps: float = 24.0, device: torch.device | str | None = None,
) -> torch.Tensor:
    """Return the one-frame LTX video RoPE intervals in patchifier token order."""
    height, width = validate_image_latent(latent)
    target = latent.device if device is None else torch.device(device)
    return make_video_position_grid(
        1, height, width, fps=fps, device=target, scale_factors=(8, 32, 32)
    )


def project_video_tokens(
    gguf_path: str | Path,
    tokens: torch.Tensor,
    *,
    device: torch.device | str,
    compute_dtype: torch.dtype = torch.float16,
) -> tuple[torch.Tensor, dict[str, object]]:
    """Apply the frozen real-GGUF patchify_proj one matrix at a time."""
    if tokens.ndim != 3 or tokens.shape[-1] != VIDEO_LATENT_CHANNELS:
        raise ValueError("video_tokens_must_have_shape_[B,T,128]")
    if not tokens.is_floating_point() or not bool(torch.isfinite(tokens).all().item()):
        raise ValueError("video_tokens_must_be_finite_floating_point")
    target = torch.device(device)
    with GGUFLinearStore(gguf_path) as store:
        source = store.tensor("patchify_proj.weight")
        if source.shape != (VIDEO_HIDDEN_WIDTH, VIDEO_LATENT_CHANNELS):
            raise ValueError(f"patchify_weight_shape_mismatch:{source.shape}")
        weight = source.dequantize("cpu").to(device=target, dtype=compute_dtype)
        bias = source.dequantize_bias("cpu")
        if bias is None or bias.numel() != VIDEO_HIDDEN_WIDTH:
            raise ValueError("patchify_bias_missing_or_invalid")
        bias = bias.to(device=target, dtype=compute_dtype)
        output = F.linear(tokens.to(device=target, dtype=compute_dtype), weight, bias)
        metadata = {
            "weight_name": source.name,
            "weight_shape": list(source.shape),
            "weight_quantization": source.quantization,
            "bias_shape": [int(bias.numel())],
        }
        del weight, bias
    if not bool(torch.isfinite(output).all().item()):
        raise RuntimeError("patchify_projection_non_finite")
    return output, metadata
