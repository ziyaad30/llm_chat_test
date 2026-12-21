"""Video text-cross-attention training primitives. Read TODO.md and dev_notes.md before edits."""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from trainer.gguf import GGUFLinearStore, dequantize_gguf_array

WIDTH = 4096
HEADS = 32
HEAD_DIM = WIDTH // HEADS


class GGUFVideoTextCrossAttention(nn.Module):
    """GGUF-backed video-query/text-context attention with video-only LoRA factors.

    Query and optional gate consume video hidden states; K/V consume text context.
    No RoPE is applied to this cross-attention path. The caller owns prompt AdaLN,
    query AdaLN, and the residual gate so they can be tested as a separate block stage.
    """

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
        prefix = f"transformer_blocks.{self.block}.attn2."
        self.to_q = self.store.tensor(prefix + "to_q.weight").lora_layer(rank, alpha, compute_dtype)
        self.to_k = self.store.tensor(prefix + "to_k.weight").lora_layer(rank, alpha, compute_dtype)
        self.to_v = self.store.tensor(prefix + "to_v.weight").lora_layer(rank, alpha, compute_dtype)
        self.to_out = self.store.tensor(prefix + "to_out.0.weight").lora_layer(rank, alpha, compute_dtype)
        tensors = {str(t.name): t for t in self.store.reader.tensors}
        self._set_norm(tensors, prefix + "q_norm.weight", "q_norm_weight")
        self._set_norm(tensors, prefix + "k_norm.weight", "k_norm_weight")
        gate_weight = prefix + "to_gate_logits.weight"
        gate_bias = prefix + "to_gate_logits.bias"
        if (gate_weight in tensors) != (gate_bias in tensors):
            raise RuntimeError("incomplete_video_cross_attention_gate")
        self.has_gate = gate_weight in tensors
        self.to_gate = (
            self.store.tensor(gate_weight).lora_layer(rank, alpha, compute_dtype, trainable=False)
            if self.has_gate else None
        )

    def _set_norm(self, tensors, name: str, attribute: str) -> None:
        tensor = tensors.get(name)
        if tensor is None:
            raise RuntimeError("missing_video_cross_attention_norm:" + name)
        shape = tuple(reversed([int(v) for v in tensor.shape]))
        value = dequantize_gguf_array(
            tensor.data, tensor.tensor_type, shape, torch.device("cpu")
        ).reshape(-1)
        if value.numel() != WIDTH:
            raise RuntimeError(f"invalid_video_cross_attention_norm_width:{name}:{value.numel()}")
        self.register_buffer(attribute, value, persistent=False)

    def forward(self, video_hidden: torch.Tensor, text_context: torch.Tensor) -> torch.Tensor:
        if video_hidden.ndim != 3 or video_hidden.shape[-1] != WIDTH:
            raise ValueError("video_hidden_must_have_shape_[B,Q,4096]")
        if text_context.ndim != 3 or text_context.shape[-1] != WIDTH:
            raise ValueError("text_context_must_have_shape_[B,K,4096]")
        if video_hidden.shape[0] != text_context.shape[0]:
            raise ValueError("video_text_batch_size_mismatch")
        if video_hidden.device != text_context.device:
            raise ValueError("video_text_device_mismatch")

        batch, query_tokens, _ = video_hidden.shape
        context_tokens = text_context.shape[1]
        query = self.to_q(video_hidden)
        key = self.to_k(text_context)
        value = self.to_v(text_context)
        query = F.rms_norm(
            query, (WIDTH,), weight=self.q_norm_weight.to(device=query.device, dtype=query.dtype), eps=1e-6
        )
        key = F.rms_norm(
            key, (WIDTH,), weight=self.k_norm_weight.to(device=key.device, dtype=key.dtype), eps=1e-6
        )
        query = query.view(batch, query_tokens, HEADS, HEAD_DIM).transpose(1, 2)
        key = key.view(batch, context_tokens, HEADS, HEAD_DIM).transpose(1, 2)
        value = value.view(batch, context_tokens, HEADS, HEAD_DIM).transpose(1, 2)
        attended = F.scaled_dot_product_attention(
            query, key, value, dropout_p=0.0, is_causal=False
        )
        attended = attended.transpose(1, 2).contiguous().view(batch, query_tokens, WIDTH)
        if self.to_gate is not None:
            gate = self.to_gate(video_hidden).view(batch, query_tokens, HEADS)
            attended = attended.view(batch, query_tokens, HEADS, HEAD_DIM)
            attended = (
                attended * (2.0 * torch.sigmoid(gate).unsqueeze(-1))
            ).reshape(batch, query_tokens, WIDTH)
        return self.to_out(attended)

    def lora_parameters(self):
        for name in ("to_q", "to_k", "to_v", "to_out"):
            layer = getattr(self, name)
            if layer is not None:
                yield from layer.parameters()

    def close(self) -> None:
        self.store.close()
