"""Validate LTX timestep sampler distributions and sequence-length shifts.
Read TODO.md and dev_notes.md before changing this runner.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import psutil
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from trainer.timestep_samplers import create_timestep_sampler


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    started = time.perf_counter()
    torch.manual_seed(20261219)
    sampler = create_timestep_sampler("shifted_logit_normal")
    batch_size = 4096
    reports = []
    for length in (64, 1024, 4096):
        samples = sampler.sample(batch_size, length, device=device)
        if not bool(torch.isfinite(samples).all().item()):
            raise RuntimeError("sampler_returned_nonfinite_values")
        if bool(((samples < 0) | (samples > 1)).any().item()):
            raise RuntimeError("sampler_values_outside_unit_interval")
        reports.append({
            "sequence_tokens": length,
            "shift": round(sampler.shift_for_sequence_length(length), 6),
            "sample_min": round(float(samples.min().item()), 6),
            "sample_max": round(float(samples.max().item()), 6),
            "sample_mean": round(float(samples.mean().item()), 6),
            "finite": True,
        })
    batch = torch.empty((3, 64, 128), device=device,
                        dtype=torch.float16 if device.type == "cuda" else torch.float32)
    if sampler.sample_for(batch).shape != (3,):
        raise RuntimeError("sample_for_shape_mismatch")
    result = {
        "status": "ok",
        "test": "ltx_image_timestep_sampler",
        "mode": "shifted_logit_normal",
        "defaults": {"std": 1.0, "eps": 0.001, "uniform_prob": 0.1},
        "device": str(device),
        "sequence_length_checks": reports,
        "sample_for_shape": [3],
        "elapsed_seconds": round(time.perf_counter() - started, 4),
        "peak_vram_allocated_bytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0,
        "ram_rss_bytes": int(psutil.Process(os.getpid()).memory_info().rss),
        "scope": "official_ltx_sampler_algorithm_and_sequence_shift; no_transformer_training",
    }
    print(json.dumps(result, separators=(",", ":")))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(json.dumps({"status": "error", "test": "ltx_image_timestep_sampler",
                          "error_type": type(error).__name__, "error": str(error)[:200]},
                         separators=(",", ":")))
        raise SystemExit(1)
