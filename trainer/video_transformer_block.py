"""Video transformer block: self-attention, text attention and FFN. Read TODO.md/dev_notes.md."""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from trainer.video_attention import WIDTH
from trainer.video_attention_block_prefix import GGUFVideoAttentionBlockPrefix
from trainer.video_feed_forward import GGUFVideoFeedForward


class GGUFVideoTransformerBlock(nn.Module):
    """Complete video-side attention + text conditioning + FFN path; audio stays frozen/outside."""

    def __init__(self, gguf_path: str | Path, block: int = 0, rank: int = 2,
                 alpha: float = 2.0, compute_dtype: torch.dtype = torch.float16):
        super().__init__()
        self.block = int(block)
        self.attention_prefix = GGUFVideoAttentionBlockPrefix(
            gguf_path, block=block, rank=rank, alpha=alpha, compute_dtype=compute_dtype
        )
        self.feed_forward = GGUFVideoFeedForward(
            gguf_path, block=block, rank=rank, alpha=alpha, compute_dtype=compute_dtype
        )

    def forward(self, video_hidden: torch.Tensor, text_context: torch.Tensor,
                timestep_modulation: torch.Tensor, position_bounds: torch.Tensor) -> torch.Tensor:
        hidden = self.attention_prefix(
            video_hidden, text_context, timestep_modulation, position_bounds
        )
        batch, tokens, width = hidden.shape
        if timestep_modulation.shape not in (
            (batch, 1, 9, WIDTH), (batch, tokens, 9, WIDTH)
        ):
            raise ValueError("timestep_modulation_must_have_shape_[B,1_or_T,9,4096]")
        table = self.attention_prefix.scale_shift_table.to(
            device=hidden.device, dtype=hidden.dtype
        )
        modulation = table[3:6][None, None] + timestep_modulation[:, :, 3:6, :]
        shift, scale, gate = modulation.unbind(dim=2)
        normalized = F.rms_norm(hidden, (WIDTH,), eps=1e-6)
        ffn_input = normalized * (1.0 + scale) + shift
        ffn_output = self.feed_forward(ffn_input)
        output = hidden + ffn_output * gate
        return output

    def lora_parameters(self):
        yield from self.attention_prefix.lora_parameters()
        yield from self.feed_forward.lora_parameters()

    def close(self) -> None:
        self.attention_prefix.close()
        self.feed_forward.close()
