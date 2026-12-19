"""Frozen Sulphur video AdaLN-single timestep conditioning.
Read TODO.md and dev_notes.md before changing this module.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from gguf import GGUFReader

from trainer.gguf import dequantize_gguf_array


def _shape(tensor) -> tuple[int, ...]:
    return tuple(reversed([int(v) for v in tensor.shape]))


def _read_config(reader) -> dict:
    field = reader.fields.get("config")
    if field is None:
        raise RuntimeError("gguf_config_missing")
    raw = field.contents()
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8")
    return json.loads(raw).get("transformer", {})


def sinusoidal_timestep(value: float, *, device: torch.device,
                        dtype: torch.dtype = torch.float16) -> torch.Tensor:
    """LTX Timesteps embedding: 256 channels, cosine then sine, max_period=10000."""
    if not math.isfinite(float(value)):
        raise ValueError("timestep_must_be_finite")
    half = 128
    t = torch.tensor([float(value)], device=device, dtype=torch.float32)
    exponent = -math.log(10000.0) * torch.arange(half, device=device, dtype=torch.float32) / half
    phase = t[:, None] * torch.exp(exponent)[None, :]
    return torch.cat((torch.cos(phase), torch.sin(phase)), dim=-1).to(dtype)


def _linear(reader_tensors, prefix: str, layer: str, x: torch.Tensor,
            device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    base = f"{prefix}.emb.timestep_embedder.{layer}"
    weight_name, bias_name = base + ".weight", base + ".bias"
    if weight_name not in reader_tensors or bias_name not in reader_tensors:
        raise RuntimeError("missing_adaln_tensor:" + weight_name)
    wt, bt = reader_tensors[weight_name], reader_tensors[bias_name]
    weight_shape, bias_shape = _shape(wt), _shape(bt)
    if len(weight_shape) != 2 or len(bias_shape) != 1 or weight_shape[0] != bias_shape[0]:
        raise RuntimeError("adaln_linear_shape_invalid:" + layer)
    weight = dequantize_gguf_array(wt.data, wt.tensor_type, weight_shape, torch.device("cpu"))
    bias = dequantize_gguf_array(bt.data, bt.tensor_type, bias_shape, torch.device("cpu"))
    y = F.linear(x, weight.to(device=device, dtype=dtype), bias.to(device=device, dtype=dtype))
    del weight, bias
    return y


@torch.inference_mode()
def compute_video_adaln(gguf_path: str | Path, sigma: float, *,
                        device: torch.device | str = "cuda",
                        compute_dtype: torch.dtype = torch.float16
                        ) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Return [1,1,9,4096] block modulation and [1,1,4096] output embedding."""
    target = torch.device(device)
    if not 0.0 <= float(sigma) <= 1.0:
        raise ValueError("sigma_must_be_between_zero_and_one")
    with GGUFReader(str(gguf_path), "r") as reader:
        config = _read_config(reader)
        scale = float(config.get("timestep_scale_multiplier", 1000.0))
        if not math.isfinite(scale) or scale <= 0:
            raise RuntimeError("invalid_timestep_scale_multiplier")
        tensors = {str(t.name): t for t in reader.tensors}
        prefix = "adaln_single"
        expected = {
            "linear_1.weight": (4096, 256), "linear_1.bias": (4096,),
            "linear_2.weight": (4096, 4096), "linear_2.bias": (4096,),
            "linear.weight": (9 * 4096, 4096), "linear.bias": (9 * 4096,),
        }
        for suffix, shape in expected.items():
            name = f"{prefix}.emb.timestep_embedder.{suffix}" if suffix.startswith("linear_") else f"{prefix}.{suffix}"
            if name not in tensors:
                raise RuntimeError("missing_adaln_tensor:" + name)
            if _shape(tensors[name]) != shape:
                raise RuntimeError(f"adaln_tensor_shape_mismatch:{name}:{_shape(tensors[name])}")

        timestep = float(sigma) * scale
        embedded = sinusoidal_timestep(timestep, device=target, dtype=compute_dtype)
        hidden = F.silu(_linear(tensors, prefix, "linear_1", embedded, target, compute_dtype))
        del embedded
        hidden2 = F.silu(_linear(tensors, prefix, "linear_2", hidden, target, compute_dtype))
        del hidden
        modulation = _linear(tensors, prefix, "linear", hidden2, target, compute_dtype)
        del hidden2
        if tuple(modulation.shape) != (1, 9 * 4096):
            raise RuntimeError("adaln_modulation_shape_invalid")
        modulation = modulation.reshape(1, 1, 9, 4096)

        # The output head uses the same sinusoidal -> linear_1 -> SiLU -> linear_2
        # embedding, but does not apply the extra SiLU used before the 9-way projection.
        embedded_out = sinusoidal_timestep(timestep, device=target, dtype=compute_dtype)
        out_hidden = F.silu(_linear(tensors, prefix, "linear_1", embedded_out, target, compute_dtype))
        del embedded_out
        output_embedding = _linear(tensors, prefix, "linear_2", out_hidden, target, compute_dtype)
        del out_hidden
        output_embedding = output_embedding[:, None, :]

    if (not bool(torch.isfinite(modulation).all().item())
            or not bool(torch.isfinite(output_embedding).all().item())):
        raise RuntimeError("adaln_output_non_finite")
    return modulation, output_embedding, {
        "timestep": timestep, "timestep_scale_multiplier": scale,
        "modulation_shape": list(modulation.shape),
        "output_embedding_shape": list(output_embedding.shape),
    }
