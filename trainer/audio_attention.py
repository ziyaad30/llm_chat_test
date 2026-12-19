"""Audio self-attention training primitives. Read TODO.md and dev_notes.md before edits."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from trainer.gguf import GGUFLinearStore, dequantize_gguf_array

WIDTH = 2048
HEADS = 32
HEAD_DIM = WIDTH // HEADS
ROPE_THETA = 10000.0
ROPE_MAX_POS = 20.0
AUDIO_SAMPLE_RATE = 16000
AUDIO_HOP_LENGTH = 160
AUDIO_DOWNSAMPLE = 4


def make_audio_position_bounds(tokens: int, device: torch.device) -> torch.Tensor:
    """Causal audio patch interval bounds [1,1,T,2], expressed in seconds."""
    if tokens <= 0:
        raise ValueError("audio_tokens_must_be_positive")
    latent = torch.arange(tokens + 1, dtype=torch.float32, device=device)
    mel = (latent * AUDIO_DOWNSAMPLE + 1 - AUDIO_DOWNSAMPLE).clamp(min=0)
    seconds = mel * AUDIO_HOP_LENGTH / AUDIO_SAMPLE_RATE
    return torch.stack((seconds[:-1], seconds[1:]), dim=-1).view(1, 1, tokens, 2)


def make_audio_split_rope(bounds: torch.Tensor, *, dtype: torch.dtype):
    if bounds.ndim != 4 or bounds.shape[1] != 1 or bounds.shape[-1] != 2:
        raise ValueError("audio_bounds_must_be_[B,1,T,2]")
    midpoint = bounds.mean(dim=-1).squeeze(1)
    fractional = midpoint.float() / ROPE_MAX_POS
    exponent = torch.linspace(0.0, 1.0, WIDTH // 2,
                              device=bounds.device, dtype=torch.float32)
    base = (ROPE_THETA ** exponent) * (torch.pi / 2.0)
    phase = base.view(1, 1, -1) * (fractional.unsqueeze(-1) * 2.0 - 1.0)
    cosine = phase.cos().reshape(bounds.shape[0], -1, HEADS, HEAD_DIM // 2).transpose(1, 2)
    sine = phase.sin().reshape(bounds.shape[0], -1, HEADS, HEAD_DIM // 2).transpose(1, 2)
    return cosine.to(dtype), sine.to(dtype)


def apply_audio_split_rope(value: torch.Tensor, frequencies) -> torch.Tensor:
    cosine, sine = frequencies
    first, second = value.chunk(2, dim=-1)
    return torch.cat((first * cosine - second * sine,
                      second * cosine + first * sine), dim=-1)


class GGUFAudioSelfAttention(nn.Module):
    """Real GGUF-backed Sulphur audio self-attention with trainable LoRA projections."""

    def __init__(self, gguf_path, block=0, rank=2, alpha=2.0,
                 compute_dtype=torch.float16):
        super().__init__()
        self.store = GGUFLinearStore(gguf_path)
        self.block = int(block)
        prefix = f"transformer_blocks.{self.block}.audio_attn1."
        self.to_q = self.store.tensor(prefix + "to_q.weight").lora_layer(rank, alpha, compute_dtype)
        self.to_k = self.store.tensor(prefix + "to_k.weight").lora_layer(rank, alpha, compute_dtype)
        self.to_v = self.store.tensor(prefix + "to_v.weight").lora_layer(rank, alpha, compute_dtype)
        self.to_out = self.store.tensor(prefix + "to_out.0.weight").lora_layer(rank, alpha, compute_dtype)
        tensors = {str(t.name): t for t in self.store.reader.tensors}
        self._set_norm(tensors, prefix + "q_norm.weight", "q_norm_weight")
        self._set_norm(tensors, prefix + "k_norm.weight", "k_norm_weight")
        gate_weight, gate_bias = prefix + "to_gate_logits.weight", prefix + "to_gate_logits.bias"
        if (gate_weight in tensors) != (gate_bias in tensors):
            raise RuntimeError("incomplete_audio_attention_gate_projection")
        self.has_gate = gate_weight in tensors
        self.to_gate = (self.store.tensor(gate_weight).lora_layer(rank, alpha, compute_dtype)
                        if self.has_gate else None)
        self.compute_dtype = compute_dtype

    def _set_norm(self, tensors, name, attribute):
        tensor = tensors.get(name)
        if tensor is None:
            raise RuntimeError("missing_audio_attention_norm:" + name)
        shape = tuple(reversed([int(v) for v in tensor.shape]))
        value = dequantize_gguf_array(tensor.data, tensor.tensor_type, shape,
                                      torch.device("cpu")).reshape(-1)
        if value.numel() != WIDTH:
            raise RuntimeError(f"invalid_audio_norm_width:{name}:{value.numel()}")
        self.register_buffer(attribute, value, persistent=False)

    def lora_parameters(self):
        for layer_name in ("to_q", "to_k", "to_v", "to_out", "to_gate"):
            layer = getattr(self, layer_name)
            if layer is not None:
                yield from layer.parameters()

    def forward(self, hidden, position_bounds):
        if hidden.ndim != 3 or hidden.shape[-1] != WIDTH:
            raise ValueError("audio_hidden_must_have_shape_[B,T,2048]")
        if position_bounds.shape[2] != hidden.shape[1]:
            raise ValueError("audio_rope_token_count_mismatch")
        batch, tokens, _ = hidden.shape
        query, key, value = self.to_q(hidden), self.to_k(hidden), self.to_v(hidden)
        query = F.rms_norm(query, (WIDTH,), weight=self.q_norm_weight.to(query.dtype), eps=1e-6)
        key = F.rms_norm(key, (WIDTH,), weight=self.k_norm_weight.to(key.dtype), eps=1e-6)
        query = query.view(batch, tokens, HEADS, HEAD_DIM).transpose(1, 2)
        key = key.view(batch, tokens, HEADS, HEAD_DIM).transpose(1, 2)
        value = value.view(batch, tokens, HEADS, HEAD_DIM).transpose(1, 2)
        frequencies = make_audio_split_rope(position_bounds, dtype=query.dtype)
        query = apply_audio_split_rope(query, frequencies)
        key = apply_audio_split_rope(key, frequencies)
        attended = F.scaled_dot_product_attention(query, key, value, dropout_p=0.0)
        attended = attended.transpose(1, 2).contiguous().view(batch, tokens, WIDTH)
        if self.to_gate is not None:
            gate = self.to_gate(hidden).view(batch, tokens, HEADS)
            attended = attended.view(batch, tokens, HEADS, HEAD_DIM)
            attended = (attended * (2.0 * torch.sigmoid(gate).unsqueeze(-1))).reshape(batch, tokens, WIDTH)
        return self.to_out(attended)

    def close(self):
        self.store.close()
