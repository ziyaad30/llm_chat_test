"""Composed video self- and text-cross-attention prefix. Read TODO.md and dev_notes.md."""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from trainer.gguf import dequantize_gguf_array
from trainer.video_attention import WIDTH, GGUFVideoSelfAttention
from trainer.video_text_cross_attention_block import GGUFVideoTextCrossAttentionBlock


class GGUFVideoAttentionBlockPrefix(nn.Module):
    """Video attn1 + attn2 prefix; audio and FFN are intentionally omitted."""

    def __init__(self, gguf_path: str | Path, block: int = 0, rank: int = 2,
                 alpha: float = 2.0, compute_dtype: torch.dtype = torch.float16):
        super().__init__()
        self.block = int(block)
        self.self_attention = GGUFVideoSelfAttention(
            gguf_path, block=block, rank=rank, alpha=alpha,
            compute_dtype=compute_dtype,
        )
        self.text_attention = GGUFVideoTextCrossAttentionBlock(
            gguf_path, block=block, rank=rank, alpha=alpha,
            compute_dtype=compute_dtype,
        )
        tensors = {str(t.name): t for t in self.self_attention.store.reader.tensors}
        name = f"transformer_blocks.{self.block}.scale_shift_table"
        tensor = tensors.get(name)
        if tensor is None:
            raise RuntimeError("missing_video_block_table:" + name)
        shape = tuple(reversed([int(v) for v in tensor.shape]))
        table = dequantize_gguf_array(
            tensor.data, tensor.tensor_type, shape, torch.device("cpu")
        )
        if tuple(table.shape) != (9, WIDTH):
            raise RuntimeError(f"invalid_video_block_table_shape:{tuple(table.shape)}")
        self.register_buffer("scale_shift_table", table, persistent=False)

    def forward(self, video_hidden: torch.Tensor, text_context: torch.Tensor,
                timestep_modulation: torch.Tensor,
                position_bounds: torch.Tensor) -> torch.Tensor:
        if video_hidden.ndim != 3 or video_hidden.shape[-1] != WIDTH:
            raise ValueError("video_hidden_must_have_shape_[B,T,4096]")
        batch, tokens, _ = video_hidden.shape
        if timestep_modulation.shape not in (
            (batch, 1, 9, WIDTH), (batch, tokens, 9, WIDTH)
        ):
            raise ValueError("timestep_modulation_must_have_shape_[B,1_or_T,9,4096]")
        if position_bounds.shape != (batch, 3, tokens, 2):
            raise ValueError("position_bounds_must_have_shape_[B,3,T,2]")
        if any(t.device != video_hidden.device for t in
               (text_context, timestep_modulation, position_bounds)):
            raise ValueError("video_prefix_inputs_must_share_device")

        dtype = video_hidden.dtype
        table = self.scale_shift_table.to(device=video_hidden.device, dtype=dtype)
        sa_mod = table[:3][None, None] + timestep_modulation[:, :, :3, :]
        shift, scale, gate = sa_mod.unbind(dim=2)
        normalized = F.rms_norm(video_hidden, (WIDTH,), eps=1e-6)
        sa_input = normalized * (1.0 + scale) + shift
        sa_output = self.self_attention(sa_input, position_bounds)
        hidden = video_hidden + sa_output * gate
        del table, sa_mod, shift, scale, gate, normalized, sa_input, sa_output

        output = self.text_attention(hidden, text_context, timestep_modulation)
        return output

    def lora_parameters(self):
        yield from self.self_attention.lora_parameters()
        yield from self.text_attention.lora_parameters()

    def close(self) -> None:
        self.self_attention.close()
        self.text_attention.close()
