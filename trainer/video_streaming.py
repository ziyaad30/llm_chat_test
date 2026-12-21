"""Streamed video-block LoRA bank and reverse-order checkpoint reload. Read TODO.md/dev_notes.md."""
from __future__ import annotations

from pathlib import Path
import ctypes
import gc
import os
import psutil
from typing import Iterable

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from trainer.video_transformer_block import GGUFVideoTransformerBlock


def trim_working_set() -> tuple[int, int]:
    """Collect garbage and ask Windows to trim this process working set."""
    process = psutil.Process(os.getpid())
    before = int(process.memory_info().rss)
    gc.collect()
    if os.name == "nt":
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        psapi.EmptyWorkingSet.argtypes = [ctypes.c_void_p]
        psapi.EmptyWorkingSet.restype = ctypes.c_int
        if not psapi.EmptyWorkingSet(kernel32.GetCurrentProcess()):
            error = ctypes.get_last_error()
            raise OSError(error, "EmptyWorkingSet failed")
    else:
        try:
            ctypes.CDLL(None).malloc_trim(0)
        except AttributeError:
            pass
    after = int(process.memory_info().rss)
    return before, after


class StreamingVideoLoRABank:
    """Persistent CPU FP32 LoRA masters with one transient GGUF block per execution.

    The GGUF-backed block object is reconstructed for each checkpoint invocation.
    Its mmap reader is retained by the projection autograd contexts until backward
    has finished, while the block/module itself is released after each invocation.
    """

    def __init__(self, gguf_path: str | Path, block_ids: Iterable[int] = range(48),
                 rank: int = 2, alpha: float = 2.0,
                 compute_dtype: torch.dtype = torch.float16, progress_callback=None,
                 trim_interval: int = 7):
        self.gguf_path = Path(gguf_path)
        self.block_ids = tuple(int(v) for v in block_ids)
        if not self.block_ids or len(set(self.block_ids)) != len(self.block_ids):
            raise ValueError("block_ids_must_be_nonempty_and_unique")
        if any(v < 0 or v >= 48 for v in self.block_ids):
            raise ValueError("block_id_out_of_range")
        self.rank, self.alpha = int(rank), float(alpha)
        self.compute_dtype = compute_dtype
        self.progress_callback = progress_callback
        self.trim_interval = int(trim_interval)
        if self.trim_interval < 1:
            raise ValueError("trim_interval_must_be_positive")
        self._trim_events = 0
        self._completed_since_trim = 0
        self._parameters: dict[int, dict[str, nn.Parameter]] = {}
        self._reload_calls = 0
        self._progress_phase = "initialization"
        self._phase_reload_calls = 0
        self._initialize_cpu_master_bank()
        self._completed_since_trim = 0

    @property
    def reload_calls(self) -> int:
        return self._reload_calls

    def _new_block(self, block_id: int) -> GGUFVideoTransformerBlock:
        return GGUFVideoTransformerBlock(
            self.gguf_path, block=block_id, rank=self.rank,
            alpha=self.alpha, compute_dtype=self.compute_dtype,
        )

    @property
    def trim_events(self) -> int:
        return self._trim_events

    def _completed_block(self, stage: str, block_id: int) -> None:
        self._completed_since_trim += 1
        if self._completed_since_trim < self.trim_interval:
            return
        before, after = trim_working_set()
        self._trim_events += 1
        self._completed_since_trim = 0
        if self.progress_callback is not None:
            self.progress_callback("working_set_trim", block_id, self._trim_events,
                                   self.trim_interval, stage, before, after)

    def _initialize_cpu_master_bank(self) -> None:
        for block_id in self.block_ids:
            if self.progress_callback is not None:
                self.progress_callback("bank_initialization_started", block_id,
                                       len(self._parameters) + 1, len(self.block_ids))
            block = self._new_block(block_id)
            try:
                self._parameters[block_id] = {
                    name: nn.Parameter(value.detach().cpu().clone(), requires_grad=True)
                    for name, value in block.named_parameters() if value.requires_grad
                }
                if self.progress_callback is not None:
                    self.progress_callback("bank_initialization_complete", block_id,
                                           len(self._parameters), len(self.block_ids))
            finally:
                block.close()
                del block
                self._completed_block("bank_initialization", block_id)

    @staticmethod
    def _inject(block: nn.Module, masters: dict[str, nn.Parameter]) -> None:
        expected = {name: value for name, value in block.named_parameters()
                    if value.requires_grad}
        if expected.keys() != masters.keys():
            missing = sorted(expected.keys() - masters.keys())
            extra = sorted(masters.keys() - expected.keys())
            raise RuntimeError(f"lora_bank_layout_mismatch:missing={missing[:3]}:extra={extra[:3]}")
        for name, parameter in masters.items():
            parent_name, _, leaf = name.rpartition(".")
            parent = block.get_submodule(parent_name) if parent_name else block
            setattr(parent, leaf, parameter)

    def parameters(self):
        for block_id in self.block_ids:
            yield from self._parameters[block_id].values()

    def block_parameters(self, block_id: int):
        return self._parameters[int(block_id)]

    def forward_block(self, block_id: int, video_hidden: torch.Tensor,
                      text_context: torch.Tensor, timestep_modulation: torch.Tensor,
                      position_bounds: torch.Tensor) -> torch.Tensor:
        block_id = int(block_id)
        if block_id not in self._parameters:
            raise KeyError(f"block_not_initialized:{block_id}")
        masters = self._parameters[block_id]

        def reload_and_run(x, context, modulation, bounds):
            self._reload_calls += 1
            if self.progress_callback is not None:
                self._phase_reload_calls += 1
                self.progress_callback(
                    "block_reload", block_id, self._phase_reload_calls,
                    len(self.block_ids), self._progress_phase, self._reload_calls,
                )
            active = self._new_block(block_id)
            try:
                self._inject(active, masters)
                return active(x, context, modulation, bounds)
            finally:
                # Projection autograd contexts retain the mmap reader until backward.
                active.close()
                del active
                self._completed_block("block_execution", block_id)

        return checkpoint(
            reload_and_run, video_hidden, text_context, timestep_modulation,
            position_bounds, use_reentrant=False, preserve_rng_state=False,
        )

    def forward(self, video_hidden: torch.Tensor, text_context: torch.Tensor,
                timestep_modulation: torch.Tensor, position_bounds: torch.Tensor,
                block_ids: Iterable[int] | None = None) -> torch.Tensor:
        order = self.block_ids if block_ids is None else tuple(int(v) for v in block_ids)
        output = video_hidden
        self._progress_phase = "forward"
        self._phase_reload_calls = 0
        self._completed_since_trim = 0
        for block_id in order:
            output = self.forward_block(
                block_id, output, text_context, timestep_modulation, position_bounds
            )
        # Forward is a distinct pass; backward checkpoint recomputation starts a fresh interval.
        self._completed_since_trim = 0
        return output

    def trim_before_backward(self) -> None:
        """Trim reclaimable process pages at the forward/backward boundary."""
        before, after = trim_working_set()
        self._trim_events += 1
        if self.progress_callback is not None:
            self.progress_callback(
                "working_set_trim", None, self._trim_events,
                self.trim_interval, "forward_to_backward", before, after,
            )

    def begin_backward_recompute(self) -> None:
        """Start a fresh 0–100% progress counter for checkpoint recomputation."""
        self._progress_phase = "backward"
        self._phase_reload_calls = 0
        self._completed_since_trim = 0

    def __call__(self, video_hidden: torch.Tensor, text_context: torch.Tensor,
                 timestep_modulation: torch.Tensor, position_bounds: torch.Tensor,
                 block_ids: Iterable[int] | None = None) -> torch.Tensor:
        """Module-style entry point used by training loops."""
        return self.forward(
            video_hidden, text_context, timestep_modulation, position_bounds,
            block_ids=block_ids,
        )

    def state_dict(self) -> dict[str, dict[str, torch.Tensor]]:
        """Return detached CPU copies of every persistent LoRA master tensor."""
        return {
            str(block_id): {
                name: parameter.detach().cpu().clone()
                for name, parameter in self._parameters[block_id].items()
            }
            for block_id in self.block_ids
        }

    def load_state_dict(self, state: dict[str, dict[str, torch.Tensor]]) -> None:
        """Restore LoRA masters after validating the exact streamed-bank layout."""
        expected_blocks = {str(block_id) for block_id in self.block_ids}
        if set(state) != expected_blocks:
            raise ValueError("checkpoint_lora_block_ids_mismatch")
        with torch.no_grad():
            for block_id in self.block_ids:
                block_state = state[str(block_id)]
                masters = self._parameters[block_id]
                if set(block_state) != set(masters):
                    raise ValueError(f"checkpoint_lora_parameter_names_mismatch:block={block_id}")
                for name, parameter in masters.items():
                    value = block_state[name]
                    if not isinstance(value, torch.Tensor) or value.shape != parameter.shape:
                        raise ValueError(f"checkpoint_lora_parameter_shape_mismatch:block={block_id}:name={name}")
                    if value.dtype != parameter.dtype:
                        raise ValueError(f"checkpoint_lora_parameter_dtype_mismatch:block={block_id}:name={name}")
                    parameter.copy_(value.to(device="cpu"))

    def zero_grad(self, set_to_none: bool = True) -> None:
        for parameter in self.parameters():
            if set_to_none:
                parameter.grad = None
            elif parameter.grad is not None:
                parameter.grad.zero_()
