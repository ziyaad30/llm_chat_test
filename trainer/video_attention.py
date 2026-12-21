"""Video attention training primitives. Read TODO.md and dev_notes.md before edits."""
from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from trainer.gguf import GGUFLinearStore, dequantize_gguf_array


WIDTH = 4096
HEADS = 32
HEAD_DIM = WIDTH // HEADS
MAX_POSITIONS = (20.0, 2048.0, 2048.0)


def make_video_position_grid(
    frames: int,
    latent_height: int,
    latent_width: int,
    *,
    fps: float,
    device: torch.device,
    scale_factors: tuple[int, int, int] = (8, 32, 32),
) -> torch.Tensor:
    """Return [1, 3, tokens, 2] pixel/time interval bounds in patchifier order."""
    if min(frames, latent_height, latent_width, *scale_factors) <= 0 or fps <= 0:
        raise ValueError("invalid_video_position_geometry")
    t, y, x = torch.meshgrid(
        torch.arange(frames, device=device, dtype=torch.float32),
        torch.arange(latent_height, device=device, dtype=torch.float32),
        torch.arange(latent_width, device=device, dtype=torch.float32),
        indexing="ij",
    )
    starts = torch.stack((t, y, x), dim=0).reshape(3, -1)
    ends = starts + 1.0
    bounds = torch.stack((starts, ends), dim=-1)
    bounds = bounds * torch.tensor(scale_factors, device=device, dtype=torch.float32).view(3, 1, 1)
    # Match the checkpoint's causal temporal coordinate correction.
    bounds[0] = (bounds[0] + 1.0 - scale_factors[0]).clamp(min=0.0) / float(fps)
    return bounds.unsqueeze(0)


def make_split_rope(
    position_bounds: torch.Tensor,
    *,
    dtype: torch.dtype,
    theta: float = 10000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    if position_bounds.ndim != 4 or position_bounds.shape[1] != 3:
        raise ValueError("position_bounds_must_be_[B,3,T,2]")
    if theta <= 1:
        raise ValueError("rope_theta_must_exceed_one")
    # LTX uses interval midpoints and interleaves frequency groups by axis.
    position = position_bounds.mean(dim=-1).permute(0, 2, 1)
    scale = torch.tensor(MAX_POSITIONS, device=position.device, dtype=torch.float32)
    normalized = position.float() / scale.view(1, 1, 3)
    per_axis = WIDTH // 6
    exponents = torch.linspace(0.0, 1.0, per_axis, device=position.device)
    base = torch.pow(torch.tensor(theta, device=position.device), exponents) * (math.pi / 2.0)
    phase = ((normalized * 2.0 - 1.0).unsqueeze(-1) * base.view(1, 1, 1, -1))
    phase = phase.transpose(-1, -2).reshape(position.shape[0], position.shape[1], -1)
    cos, sin = phase.cos(), phase.sin()
    half_width = WIDTH // 2
    if cos.shape[-1] > half_width:
        raise RuntimeError("rope_frequency_overflow")
    missing = half_width - cos.shape[-1]
    if missing:
        cos = torch.cat((torch.ones_like(cos[..., :missing]), cos), dim=-1)
        sin = torch.cat((torch.zeros_like(sin[..., :missing]), sin), dim=-1)
    cos = cos.reshape(position.shape[0], position.shape[1], HEADS, HEAD_DIM // 2).transpose(1, 2)
    sin = sin.reshape(position.shape[0], position.shape[1], HEADS, HEAD_DIM // 2).transpose(1, 2)
    return cos.to(dtype), sin.to(dtype)


def apply_split_rope(
    value: torch.Tensor,
    frequencies: tuple[torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    cosine, sine = frequencies
    left, right = value.chunk(2, dim=-1)
    return torch.cat((left * cosine - right * sine, right * cosine + left * sine), dim=-1)


class GGUFVideoSelfAttention(nn.Module):
    """Real GGUF-backed Sulphur video self-attention with trainable projection LoRAs."""

    def __init__(
        self,
        gguf_path: str | Path,
        block: int = 0,
        rank: int = 2,
        alpha: float = 2.0,
        compute_dtype: torch.dtype = torch.float16,
    ):
        super().__init__()
        self.store = GGUFLinearStore(gguf_path)
        self.block = int(block)
        prefix = f"transformer_blocks.{self.block}.attn1."
        self.to_q = self.store.tensor(prefix + "to_q.weight").lora_layer(rank, alpha, compute_dtype)
        self.to_k = self.store.tensor(prefix + "to_k.weight").lora_layer(rank, alpha, compute_dtype)
        self.to_v = self.store.tensor(prefix + "to_v.weight").lora_layer(rank, alpha, compute_dtype)
        self.to_out = self.store.tensor(prefix + "to_out.0.weight").lora_layer(rank, alpha, compute_dtype)
        tensors = {str(t.name): t for t in self.store.reader.tensors}
        self._readers = [self.store.reader]
        self._set_norm(tensors, prefix + "q_norm.weight", "q_norm_weight")
        self._set_norm(tensors, prefix + "k_norm.weight", "k_norm_weight")
        gate_weight = prefix + "to_gate_logits.weight"
        gate_bias = prefix + "to_gate_logits.bias"
        if (gate_weight in tensors) != (gate_bias in tensors):
            raise RuntimeError("incomplete_attention_gate_projection")
        self.has_gate = gate_weight in tensors
        if self.has_gate:
            self.to_gate = self.store.tensor(gate_weight).lora_layer(rank, alpha, compute_dtype, trainable=False)
        else:
            self.to_gate = None

    def _set_norm(self, tensors, name: str, attribute: str) -> None:
        tensor = tensors.get(name)
        if tensor is None:
            raise RuntimeError("missing_attention_norm:" + name)
        shape = tuple(reversed([int(v) for v in tensor.shape]))
        value = dequantize_gguf_array(
            tensor.data, tensor.tensor_type, shape, torch.device("cpu")
        ).reshape(-1)
        if value.numel() != WIDTH:
            raise RuntimeError(f"invalid_norm_width:{name}:{value.numel()}")
        self.register_buffer(attribute, value, persistent=False)

    def forward(
        self,
        hidden: torch.Tensor,
        position_bounds: torch.Tensor,
    ) -> torch.Tensor:
        if hidden.ndim != 3 or hidden.shape[-1] != WIDTH:
            raise ValueError("hidden_must_have_shape_[B,T,4096]")
        if position_bounds.shape[2] != hidden.shape[1]:
            raise ValueError("rope_token_count_mismatch")
        query = self.to_q(hidden)
        key = self.to_k(hidden)
        value = self.to_v(hidden)
        query = F.rms_norm(query, (WIDTH,), weight=self.q_norm_weight.to(device=query.device, dtype=query.dtype), eps=1e-5)
        key = F.rms_norm(key, (WIDTH,), weight=self.k_norm_weight.to(device=key.device, dtype=key.dtype), eps=1e-5)
        batch, tokens, _ = query.shape
        query = query.view(batch, tokens, HEADS, HEAD_DIM).transpose(1, 2)
        key = key.view(batch, tokens, HEADS, HEAD_DIM).transpose(1, 2)
        value = value.view(batch, tokens, HEADS, HEAD_DIM).transpose(1, 2)
        frequencies = make_split_rope(position_bounds, dtype=query.dtype)
        query = apply_split_rope(query, frequencies)
        key = apply_split_rope(key, frequencies)
        attended = F.scaled_dot_product_attention(
            query, key, value, dropout_p=0.0, is_causal=False
        )
        attended = attended.transpose(1, 2).contiguous().view(batch, tokens, WIDTH)
        if self.to_gate is not None:
            # Sulphur's gate emits one scalar per attention head, not per feature.
            gate = self.to_gate(hidden).view(batch, tokens, HEADS)
            attended = attended.view(batch, tokens, HEADS, HEAD_DIM)
            attended = attended * (2.0 * torch.sigmoid(gate).unsqueeze(-1))
            attended = attended.reshape(batch, tokens, WIDTH)
        return self.to_out(attended)

    def lora_parameters(self):
        for name in ("to_q", "to_k", "to_v", "to_out"):
            layer = getattr(self, name)
            if layer is not None:
                yield from layer.parameters()

    def close(self) -> None:
        self.store.close()
