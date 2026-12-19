"""Standalone PyTorch implementation of the LTX-2 1D AV embeddings connector.

Architecture and tensor naming follow the public LTX-2 Embeddings1DConnector
specification. No ComfyUI modules are imported.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


def _frequency_indices(theta: float, inner_dim: int) -> torch.Tensor:
    powers = np.power(
        theta,
        np.linspace(0.0, 1.0, inner_dim // 2, dtype=np.float64),
    )
    return torch.tensor(powers * math.pi / 2.0, dtype=torch.float32)


def _rotation_matrix(
    length: int,
    inner_dim: int,
    heads: int,
    device: torch.device,
    dtype: torch.dtype,
    max_pos: int = 4096,
) -> torch.Tensor:
    indices = _frequency_indices(10000.0, inner_dim).to(device=device)
    positions = torch.arange(length, device=device, dtype=torch.float32)
    fractional = positions.view(1, 1, length) / float(max_pos)
    freqs = (indices.view(1, -1, 1) * (fractional * 2.0 - 1.0)).transpose(-1, -2).flatten(2)
    pad = inner_dim // 2 - freqs.shape[-1]
    if pad < 0:
        raise RuntimeError(f"Connector RoPE frequency width overflow: {freqs.shape[-1]}")
    cos = freqs.cos().to(dtype)
    sin = freqs.sin().to(dtype)
    if pad:
        cos = torch.cat((torch.ones_like(cos[..., :pad]), cos), dim=-1)
        sin = torch.cat((torch.zeros_like(sin[..., :pad]), sin), dim=-1)
    batch, tokens, half = cos.shape
    cos = cos.reshape(batch, tokens, heads, half // heads)
    sin = sin.reshape(batch, tokens, heads, half // heads)
    matrix = torch.stack((cos, -sin, sin, cos), dim=-1)
    return matrix.reshape(*matrix.shape[:-1], 2, 2)


def _apply_split_rope(x: torch.Tensor, matrix: torch.Tensor) -> torch.Tensor:
    original = x.shape
    x = x.reshape(x.shape[0], x.shape[1], matrix.shape[2], -1)
    paired = x.reshape(*x.shape[:-1], 2, -1).movedim(-2, -1).unsqueeze(-2)
    paired = paired.to(matrix.dtype)
    rotated = matrix[..., 0] * paired[..., 0] + matrix[..., 1] * paired[..., 1]
    rotated = rotated.movedim(-1, -2).reshape(x.shape).to(x.dtype)
    return rotated.reshape(original)


class _Attention1D(nn.Module):
    def __init__(
        self,
        dim: int,
        heads: int,
        head_dim: int,
        *,
        apply_gated_attention: bool,
        dtype: torch.dtype,
        device: torch.device,
    ):
        super().__init__()
        inner = heads * head_dim
        self.heads = heads
        self.head_dim = head_dim
        self.q_norm = nn.RMSNorm(inner, eps=1e-5, dtype=dtype, device=device)
        self.k_norm = nn.RMSNorm(inner, eps=1e-5, dtype=dtype, device=device)
        self.to_q = nn.Linear(dim, inner, bias=True, dtype=dtype, device=device)
        self.to_k = nn.Linear(dim, inner, bias=True, dtype=dtype, device=device)
        self.to_v = nn.Linear(dim, inner, bias=True, dtype=dtype, device=device)
        self.to_out = nn.Sequential(
            nn.Linear(inner, dim, dtype=dtype, device=device),
            nn.Dropout(0.0),
        )
        self.to_gate_logits = (
            nn.Linear(dim, heads, bias=True, dtype=dtype, device=device)
            if apply_gated_attention else None
        )

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None,
        rope: torch.Tensor,
    ) -> torch.Tensor:
        batch, tokens, _ = x.shape
        q = self.q_norm(self.to_q(x))
        k = self.k_norm(self.to_k(x))
        v = self.to_v(x)
        q = _apply_split_rope(q, rope)
        k = _apply_split_rope(k, rope)
        q = q.reshape(batch, tokens, self.heads, self.head_dim).transpose(1, 2)
        k = k.reshape(batch, tokens, self.heads, self.head_dim).transpose(1, 2)
        v = v.reshape(batch, tokens, self.heads, self.head_dim).transpose(1, 2)
        attended = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, dropout_p=0.0
        )
        attended = attended.transpose(1, 2).contiguous()
        if self.to_gate_logits is not None:
            gate_logits = self.to_gate_logits(x)
            attended = attended.view(batch, tokens, self.heads, self.head_dim)
            gates = 2.0 * torch.sigmoid(gate_logits)
            attended = (attended * gates.unsqueeze(-1)).reshape(batch, tokens, -1)
        else:
            attended = attended.reshape(batch, tokens, -1)
        return self.to_out(attended)


class _TransformerBlock1D(nn.Module):
    def __init__(
        self,
        dim: int,
        heads: int,
        head_dim: int,
        *,
        apply_gated_attention: bool,
        dtype: torch.dtype,
        device: torch.device,
    ):
        super().__init__()
        self.attn1 = _Attention1D(
            dim,
            heads,
            head_dim,
            apply_gated_attention=apply_gated_attention,
            dtype=dtype,
            device=device,
        )
        self.ff = nn.Module()
        self.ff.net = nn.Sequential(
            nn.Module(),
            nn.Dropout(0.0),
            nn.Linear(dim * 4, dim, bias=True, dtype=dtype, device=device),
        )
        self.ff.net[0].proj = nn.Linear(
            dim, dim * 4, bias=True, dtype=dtype, device=device
        )

    def forward(
        self,
        hidden: torch.Tensor,
        mask: torch.Tensor | None,
        rope: torch.Tensor,
    ) -> torch.Tensor:
        norm = F.rms_norm(hidden, (hidden.shape[-1],), eps=1e-6)
        hidden = hidden + self.attn1(norm, mask, rope)
        norm = F.rms_norm(hidden, (hidden.shape[-1],), eps=1e-6)
        ff = F.gelu(self.ff.net[0].proj(norm), approximate="tanh")
        hidden = hidden + self.ff.net[2](ff)
        return hidden


class StandaloneEmbeddings1DConnector(nn.Module):
    def __init__(
        self,
        attention_head_dim: int = 128,
        num_attention_heads: int = 30,
        num_layers: int = 2,
        positional_embedding_max_pos=(4096,),
        num_learnable_registers: int = 128,
        apply_gated_attention: bool = True,
        *,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device = torch.device("cpu"),
    ):
        super().__init__()
        self.inner_dim = int(attention_head_dim) * int(num_attention_heads)
        self.num_attention_heads = int(num_attention_heads)
        self.positional_embedding_max_pos = tuple(positional_embedding_max_pos)
        self.num_learnable_registers = int(num_learnable_registers)
        self.transformer_1d_blocks = nn.ModuleList([
            _TransformerBlock1D(
                self.inner_dim,
                self.num_attention_heads,
                int(attention_head_dim),
                apply_gated_attention=apply_gated_attention,
                dtype=dtype,
                device=device,
            )
            for _ in range(int(num_layers))
        ])
        self.learnable_registers = nn.Parameter(
            torch.empty(
                self.num_learnable_registers,
                self.inner_dim,
                dtype=dtype,
                device=device,
            )
        )

    def _prepare_input(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        if hidden_states.ndim != 3 or hidden_states.shape[-1] != self.inner_dim:
            raise ValueError(
                f"Expected connector input [B,T,{self.inner_dim}], got {tuple(hidden_states.shape)}"
            )
        batch, input_tokens, _ = hidden_states.shape
        if self.num_learnable_registers:
            register_copies = math.ceil(
                max(1024, input_tokens) / self.num_learnable_registers
            )
            registers = torch.tile(
                self.learnable_registers.to(hidden_states),
                (register_copies, 1),
            )
            target_tokens = register_copies * self.num_learnable_registers
            register_suffix = registers[input_tokens:target_tokens]
            hidden_states = torch.cat(
                (
                    hidden_states,
                    register_suffix.unsqueeze(0).repeat(batch, 1, 1),
                ),
                dim=1,
            )
            del registers, register_suffix
            if attention_mask is not None:
                attention_mask = torch.zeros(
                    (1, 1, 1, hidden_states.shape[1]),
                    dtype=attention_mask.dtype,
                    device=attention_mask.device,
                )
        matrix = _rotation_matrix(
            hidden_states.shape[1],
            self.inner_dim,
            self.num_attention_heads,
            hidden_states.device,
            hidden_states.dtype,
            self.positional_embedding_max_pos[0],
        )
        return hidden_states, attention_mask, matrix

    def forward_streaming(
        self,
        hidden_states: torch.Tensor,
        block_loader,
        attention_mask: torch.Tensor | None = None,
        execution_device: torch.device | None = None,
        num_layers: int = 8,
        after_block=None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Execute blocks supplied one at a time by block_loader.

        after_block runs after the block module is deleted, allowing the
        caller to collect CPU allocations and trim memory at every boundary.
        """
        if execution_device is None:
            execution_device = hidden_states.device
        execution_device = torch.device(execution_device)
        if execution_device.type == "cuda" and execution_device.index is None:
            execution_device = torch.device("cuda", torch.cuda.current_device())
        if hidden_states.device != execution_device:
            raise RuntimeError(
                f"Connector input is on {hidden_states.device}; expected {execution_device}"
            )
        hidden_states, attention_mask, matrix = self._prepare_input(
            hidden_states, attention_mask
        )
        for block_index in range(int(num_layers)):
            block = block_loader(block_index)
            block.to(device=execution_device, dtype=hidden_states.dtype)
            if any(parameter.device != execution_device for parameter in block.parameters()):
                raise RuntimeError("Connector block failed to move to its execution device")
            hidden_states = block(hidden_states, attention_mask, matrix)
            if hidden_states.device != execution_device:
                raise RuntimeError("Connector block executed on an unexpected device")
            del block
            if after_block is not None:
                after_block(block_index)
            elif execution_device.type == "cuda":
                torch.cuda.empty_cache()
        hidden_states = F.rms_norm(
            hidden_states, (hidden_states.shape[-1],), eps=1e-6
        )
        return hidden_states, attention_mask

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        execution_device: torch.device | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        requested_device = (
            torch.device(execution_device)
            if execution_device is not None
            else hidden_states.device
        )
        if requested_device.type == "cuda":
            raise RuntimeError(
                "CUDA connector execution must use forward_streaming()"
            )
        hidden_states, attention_mask, matrix = self._prepare_input(
            hidden_states, attention_mask
        )
        for block in self.transformer_1d_blocks:
            hidden_states = block(hidden_states, attention_mask, matrix)
        hidden_states = F.rms_norm(
            hidden_states, (hidden_states.shape[-1],), eps=1e-6
        )
        return hidden_states, attention_mask
