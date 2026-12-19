"""Video FFN with frozen GGUF base projections and video-only LoRA. Read TODO.md/dev_notes.md."""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from trainer.gguf import GGUFLinearStore
from trainer.video_attention import WIDTH


class GGUFVideoFeedForward(nn.Module):
    """LTX video FFN: GELU(tanh)(ff.net.0.proj) then ff.net.2."""

    def __init__(self, gguf_path: str | Path, block: int = 0, rank: int = 2,
                 alpha: float = 2.0, compute_dtype: torch.dtype = torch.float16):
        super().__init__()
        self.store = GGUFLinearStore(gguf_path)
        prefix = f"transformer_blocks.{int(block)}.ff."
        self.proj_in = self.store.tensor(prefix + "net.0.proj.weight").lora_layer(
            rank, alpha, compute_dtype
        )
        self.proj_out = self.store.tensor(prefix + "net.2.weight").lora_layer(
            rank, alpha, compute_dtype
        )
        if self.proj_in.shape[1] != WIDTH or self.proj_out.shape[0] != WIDTH:
            raise RuntimeError("invalid_video_ffn_model_width")
        if self.proj_in.shape[0] != self.proj_out.shape[1]:
            raise RuntimeError("video_ffn_intermediate_width_mismatch")
        self.intermediate_width = self.proj_in.shape[0]

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        if hidden.ndim != 3 or hidden.shape[-1] != WIDTH:
            raise ValueError("video_ffn_input_must_have_shape_[B,T,4096]")
        projected = self.proj_in(hidden)
        activated = F.gelu(projected, approximate="tanh")
        del projected
        output = self.proj_out(activated)
        return output

    def lora_parameters(self):
        yield from self.proj_in.parameters()
        yield from self.proj_out.parameters()

    def close(self) -> None:
        self.store.close()
