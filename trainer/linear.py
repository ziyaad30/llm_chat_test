"""GGUF frozen-linear autograd and CPU-master LoRA. Read TODO.md/dev_notes.md first."""
from __future__ import annotations

from typing import Any, Callable, Sequence

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


DequantFn = Callable[[Any, Any, Sequence[int], torch.device], torch.Tensor]


class FrozenGGUFLinearFn(torch.autograd.Function):
    """Frozen quantized linear projection with transient weight materialization.

    qweight_cpu is retained as a CPU tensor/NumPy mmap view reference. dequant_fn receives the
    quantized tensor, GGUF type, (out_features, in_features), and target device.
    It must return a dense matrix in standard PyTorch Linear orientation.
    """

    @staticmethod
    def forward(ctx, x, qweight_cpu, bias_cpu, qtype, shape, dequant_fn, compute_dtype, reader_owner):
        if x.ndim < 1:
            raise ValueError("Input must have at least one dimension.")
        out_features, in_features = map(int, shape)
        if x.shape[-1] != in_features:
            raise ValueError(f"Expected input width {in_features}, got {x.shape[-1]}.")

        ctx.qweight_cpu = qweight_cpu
        ctx.bias_cpu = bias_cpu
        ctx.qtype = qtype
        ctx.shape = (out_features, in_features)
        ctx.dequant_fn = dequant_fn
        ctx.compute_dtype = compute_dtype
        # Keep the GGUF mmap owner alive through checkpoint recomputation/backward.
        ctx.reader_owner = reader_owner
        ctx.input_dtype = x.dtype
        ctx.input_device = x.device

        w = dequant_fn(qweight_cpu, qtype, ctx.shape, x.device)
        if tuple(w.shape) != ctx.shape:
            raise ValueError(f"Dequantizer returned {tuple(w.shape)}; expected {ctx.shape}.")
        w = w.to(device=x.device, dtype=compute_dtype)
        bias = None if bias_cpu is None else bias_cpu.to(device=x.device, dtype=compute_dtype)
        out = F.linear(x.to(compute_dtype), w, bias)
        del w, bias
        return out.to(dtype=x.dtype)

    @staticmethod
    def backward(ctx, grad_output):
        if not ctx.needs_input_grad[0]:
            return None, None, None, None, None, None, None, None

        w = ctx.dequant_fn(
            ctx.qweight_cpu, ctx.qtype, ctx.shape, ctx.input_device
        ).to(device=grad_output.device, dtype=torch.float32)

        # Accumulate the input-gradient matrix product in FP32.
        grad_x = torch.matmul(
            grad_output.to(torch.float32), w
        ).to(dtype=ctx.input_dtype)
        del w
        return grad_x, None, None, None, None, None, None, None


class GGUFLoraLinear(nn.Module):
    """Frozen GGUF projection plus trainable FP32 LoRA A/B factors."""

    def __init__(
        self,
        qweight_cpu: torch.Tensor,
        qtype: Any,
        shape: Sequence[int],
        dequant_fn: DequantFn,
        rank: int = 16,
        alpha: float = 16.0,
        bias_cpu: torch.Tensor | None = None,
        compute_dtype: torch.dtype = torch.float16,
        trainable: bool = True,
    ):
        super().__init__()
        if isinstance(qweight_cpu, torch.Tensor) and qweight_cpu.device.type != "cpu":
            raise ValueError("Quantized GGUF storage must remain on CPU.")
        if not isinstance(qweight_cpu, (torch.Tensor, np.ndarray)):
            raise TypeError("qweight_cpu must be a CPU tensor or GGUF NumPy view.")
        if rank < 1:
            raise ValueError("rank must be positive.")

        out_features, in_features = map(int, shape)
        self.qweight_cpu = qweight_cpu
        self.bias_cpu = bias_cpu
        self.qtype = qtype
        self.shape = (out_features, in_features)
        self.dequant_fn = dequant_fn
        self.compute_dtype = compute_dtype
        self.scale = float(alpha) / int(rank)

        self.lora_A = nn.Linear(in_features, rank, bias=False, dtype=torch.float32)
        self.lora_B = nn.Linear(rank, out_features, bias=False, dtype=torch.float32)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=5**0.5)
        nn.init.zeros_(self.lora_B.weight)
        self.trainable = bool(trainable)
        if not self.trainable:
            self.lora_A.weight.requires_grad_(False)
            self.lora_B.weight.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = FrozenGGUFLinearFn.apply(
            x, self.qweight_cpu, self.bias_cpu, self.qtype,
            self.shape, self.dequant_fn, self.compute_dtype,
            getattr(self, "_gguf_reader", None),
        )
        if not self.trainable:
            return base
        # Keep FP32 master factors on CPU; differentiable transfers make their
        # gradients accumulate on the persistent CPU Parameters.
        device = x.device
        lora_input = x.to(device=device, dtype=torch.float32)
        a = self.lora_A.weight.to(device=device)
        b = self.lora_B.weight.to(device=device)
        lora = F.linear(F.linear(lora_input, a), b)
        return base + (lora * self.scale).to(dtype=base.dtype)
