"""Frozen real-GGUF video output head for still-image velocity prediction.
Read TODO.md and dev_notes.md before changing this module.
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from trainer.gguf import GGUFLinearStore, dequantize_gguf_array


class GGUFVideoOutputHead(nn.Module):
    """Final LayerNorm/AdaLN/output projection; no trainable parameters."""

    def __init__(self, gguf_path: str | Path, device: torch.device | str,
                 compute_dtype: torch.dtype = torch.float16):
        super().__init__()
        target = torch.device(device)
        with GGUFLinearStore(gguf_path) as store:
            source = store.tensor("proj_out.weight")
            if source.shape != (128, 4096):
                raise RuntimeError(f"proj_out_weight_shape_mismatch:{source.shape}")
            weight = source.dequantize("cpu").to(device=target, dtype=compute_dtype)
            bias = source.dequantize_bias("cpu")
            if bias is not None:
                bias = bias.to(device=target, dtype=compute_dtype)
            tensors = {str(t.name): t for t in store.reader.tensors}
            table_tensor = tensors.get("scale_shift_table")
            if table_tensor is None:
                raise RuntimeError("missing_global_scale_shift_table")
            table_shape = tuple(reversed([int(v) for v in table_tensor.shape]))
            table = dequantize_gguf_array(
                table_tensor.data, table_tensor.tensor_type, table_shape, torch.device("cpu")
            )
            if tuple(table.shape) != (2, 4096):
                raise RuntimeError(f"global_scale_shift_table_shape_mismatch:{tuple(table.shape)}")
        self.register_buffer("weight", weight, persistent=False)
        self.register_buffer("bias", bias, persistent=False)
        self.register_buffer("scale_shift_table", table.to(device=target, dtype=compute_dtype), persistent=False)

    def forward(self, hidden: torch.Tensor, output_timestep_embedding: torch.Tensor) -> torch.Tensor:
        if hidden.ndim != 3 or hidden.shape[-1] != 4096:
            raise ValueError("hidden_must_have_shape_[B,T,4096]")
        batch = hidden.shape[0]
        if output_timestep_embedding.shape not in ((batch, 1, 4096), (batch, hidden.shape[1], 4096)):
            raise ValueError("output_timestep_embedding_must_have_shape_[B,1_or_T,4096]")
        if output_timestep_embedding.device != hidden.device:
            raise ValueError("output_timestep_embedding_device_mismatch")
        table = self.scale_shift_table.to(device=hidden.device, dtype=hidden.dtype)
        modulation = table[None, None] + output_timestep_embedding.to(hidden.dtype).unsqueeze(2)
        shift, scale = modulation.unbind(dim=2)
        normalized = F.layer_norm(hidden, (4096,), eps=1e-6)
        normalized = normalized * (1.0 + scale) + shift
        return F.linear(normalized, self.weight.to(hidden.dtype),
                        None if self.bias is None else self.bias.to(hidden.dtype))
