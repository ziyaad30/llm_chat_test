"""Video text-cross-attention block prefix. Read TODO.md and dev_notes.md before edits."""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from trainer.gguf import dequantize_gguf_array
from trainer.video_cross_attention import WIDTH, GGUFVideoTextCrossAttention


class GGUFVideoTextCrossAttentionBlock(nn.Module):
    """Video attn2 including query AdaLN, prompt K/V modulation and gated residual."""

    def __init__(
        self,
        gguf_path: str | Path,
        block: int = 0,
        rank: int = 2,
        alpha: float = 2.0,
        compute_dtype: torch.dtype = torch.float16,
    ):
        super().__init__()
        self.attention = GGUFVideoTextCrossAttention(
            gguf_path, block=block, rank=rank, alpha=alpha,
            compute_dtype=compute_dtype,
        )
        tensors = {str(t.name): t for t in self.attention.store.reader.tensors}
        prefix = f"transformer_blocks.{int(block)}."
        self.register_buffer(
            "scale_shift_table",
            self._read_table(tensors, prefix + "scale_shift_table", (9, WIDTH)),
            persistent=False,
        )
        self.register_buffer(
            "prompt_scale_shift_table",
            self._read_table(tensors, prefix + "prompt_scale_shift_table", (2, WIDTH)),
            persistent=False,
        )

    @staticmethod
    def _read_table(tensors, name: str, expected_shape: tuple[int, ...]) -> torch.Tensor:
        tensor = tensors.get(name)
        if tensor is None:
            raise RuntimeError("missing_video_block_table:" + name)
        shape = tuple(reversed([int(v) for v in tensor.shape]))
        value = dequantize_gguf_array(
            tensor.data, tensor.tensor_type, shape, torch.device("cpu")
        )
        if tuple(value.shape) != expected_shape:
            raise RuntimeError(
                f"invalid_video_block_table_shape:{name}:{tuple(value.shape)}"
            )
        return value

    def forward(
        self,
        video_hidden: torch.Tensor,
        text_context: torch.Tensor,
        timestep_modulation: torch.Tensor,
    ) -> torch.Tensor:
        if video_hidden.ndim != 3 or video_hidden.shape[-1] != WIDTH:
            raise ValueError("video_hidden_must_have_shape_[B,Q,4096]")
        batch, query_tokens, _ = video_hidden.shape
        if text_context.ndim != 3 or text_context.shape[0] != batch:
            raise ValueError("text_context_batch_or_rank_invalid")
        if timestep_modulation.shape not in (
            (batch, 1, 9, WIDTH), (batch, query_tokens, 9, WIDTH)
        ):
            raise ValueError("timestep_modulation_must_have_shape_[B,1_or_Q,9,4096]")
        if text_context.device != video_hidden.device or timestep_modulation.device != video_hidden.device:
            raise ValueError("video_block_inputs_must_share_device")

        dtype = video_hidden.dtype
        table = self.scale_shift_table.to(device=video_hidden.device, dtype=dtype)
        ca_mod = table[6:9][None, None] + timestep_modulation[:, :, 6:9, :]
        shift_q, scale_q, residual_gate = ca_mod.unbind(dim=2)
        normalized = F.rms_norm(video_hidden, (WIDTH,), eps=1e-6)
        query_input = normalized * (1.0 + scale_q) + shift_q
        del table, ca_mod, shift_q, scale_q, normalized

        prompt = self.prompt_scale_shift_table.to(device=text_context.device, dtype=text_context.dtype)
        shift_kv, scale_kv = prompt.unbind(dim=0)
        context_input = text_context * (1.0 + scale_kv[None, None]) + shift_kv[None, None]
        del prompt, shift_kv, scale_kv

        attended = self.attention(query_input, context_input)
        output = video_hidden + attended * residual_gate
        return output

    def lora_parameters(self):
        yield from self.attention.lora_parameters()

    def close(self) -> None:
        self.attention.close()
