"""LTX flow-matching timestep samplers. Read TODO.md and dev_notes.md first."""
from __future__ import annotations

import torch


class UniformTimestepSampler:
    """Uniform sigma sampler from the official LTX trainer contract."""

    def __init__(self, min_value: float = 0.0, max_value: float = 1.0):
        if not 0.0 <= min_value < max_value <= 1.0:
            raise ValueError("uniform_bounds_must_satisfy_0<=min<max<=1")
        self.min_value = float(min_value)
        self.max_value = float(max_value)

    def sample(self, batch_size: int, seq_length: int | None = None,
               device: torch.device | str | None = None) -> torch.Tensor:
        del seq_length
        return torch.rand(batch_size, device=device) * (self.max_value - self.min_value) + self.min_value

    def sample_for(self, batch: torch.Tensor) -> torch.Tensor:
        if batch.ndim != 3:
            raise ValueError("batch_must_have_shape_[B,T,C]")
        return self.sample(batch.shape[0], device=batch.device)


class ShiftedLogitNormalTimestepSampler:
    """Sequence-length-shifted, stretched logit-normal sampler used by LTX-2."""

    def __init__(self, std: float = 1.0, eps: float = 1e-3, uniform_prob: float = 0.1):
        if std <= 0:
            raise ValueError("std_must_be_positive")
        if not 0.0 < eps < 0.5:
            raise ValueError("eps_must_be_between_0_and_0.5")
        if not 0.0 <= uniform_prob <= 1.0:
            raise ValueError("uniform_prob_must_be_in_[0,1]")
        self.std = float(std)
        self.eps = float(eps)
        self.uniform_prob = float(uniform_prob)
        self.normal_999_percentile = 3.0902 * self.std
        self.normal_005_percentile = -2.5758 * self.std

    @staticmethod
    def shift_for_sequence_length(seq_length: int) -> float:
        if seq_length < 1:
            raise ValueError("seq_length_must_be_positive")
        slope = (2.05 - 0.95) / (4096 - 1024)
        return slope * seq_length + (0.95 - slope * 1024)

    def sample(self, batch_size: int, seq_length: int,
               device: torch.device | str | None = None) -> torch.Tensor:
        if batch_size < 1:
            raise ValueError("batch_size_must_be_positive")
        mu = self.shift_for_sequence_length(int(seq_length))
        normal = torch.randn((batch_size,), device=device) * self.std + mu
        logitnormal = torch.sigmoid(normal)
        upper = torch.sigmoid(torch.tensor(mu + self.normal_999_percentile, device=device))
        lower = torch.sigmoid(torch.tensor(mu + self.normal_005_percentile, device=device))
        stretched = (logitnormal - lower) / (upper - lower)
        stretched = torch.where(stretched >= self.eps, stretched, 2.0 * self.eps - stretched)
        stretched = torch.clamp(stretched, 0.0, 1.0)
        uniform = (1.0 - self.eps) * torch.rand((batch_size,), device=device) + self.eps
        choose = torch.rand((batch_size,), device=device)
        return torch.where(choose > self.uniform_prob, stretched, uniform)

    def sample_for(self, batch: torch.Tensor) -> torch.Tensor:
        if batch.ndim != 3:
            raise ValueError("batch_must_have_shape_[B,T,C]")
        return self.sample(batch.shape[0], batch.shape[1], device=batch.device)


def create_timestep_sampler(mode: str = "shifted_logit_normal", **params):
    """Build a sampler using LTX trainer mode names and parameter defaults."""
    if mode == "uniform":
        return UniformTimestepSampler(**params)
    if mode == "shifted_logit_normal":
        return ShiftedLogitNormalTimestepSampler(**params)
    raise ValueError(f"unsupported_timestep_sampling_mode:{mode}")
