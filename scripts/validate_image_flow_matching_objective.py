"""Short CUDA/CPU check of the still-image flow-matching objective.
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

from trainer.video_diffusion_objective import (
    image_velocity_loss, prepare_image_diffusion_batch, recover_clean_tokens,
)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    clean = torch.randn((1, 64, 128), device=device, dtype=dtype)
    noise = torch.randn_like(clean)
    sigma = torch.tensor([0.37], device=device, dtype=torch.float32)
    prepared = prepare_image_diffusion_batch(clean, sigma, noise=noise)
    # Exact conditional flow-matching target for x_sigma=(1-sigma)x0+sigma*noise.
    expected_noisy = (1.0 - sigma.to(dtype).view(1, 1, 1)) * clean + sigma.to(dtype).view(1, 1, 1) * noise
    noisy_error = float((prepared.noisy_tokens.float() - expected_noisy.float()).abs().max().item())
    target_error = float((prepared.velocity_targets.float() - (noise - clean).float()).abs().max().item())
    prediction = torch.nn.Parameter(torch.zeros_like(clean, dtype=torch.float32))
    loss = image_velocity_loss(prediction, prepared)
    loss.backward()
    if prediction.grad is None or not bool(torch.isfinite(prediction.grad).all().item()):
        raise RuntimeError("objective_gradient_invalid")
    reconstructed = recover_clean_tokens(prepared.noisy_tokens, prepared.velocity_targets, sigma)
    reconstruction_error = float((reconstructed.float() - clean.float()).abs().max().item())
    if noisy_error > 1e-3 or target_error > 1e-3 or reconstruction_error > 2e-3:
        raise RuntimeError("flow_matching_contract_parity_failed")
    if not bool(torch.isfinite(loss).item()) or not bool((prediction.grad != 0).any().item()):
        raise RuntimeError("objective_loss_or_gradient_invalid")
    if prepared.timesteps.tolist() != [370]:
        raise RuntimeError("timestep_scaling_mismatch")
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    result = {
        "status": "ok",
        "test": "still_image_flow_matching_objective",
        "device": str(device),
        "compute_dtype": str(dtype),
        "latent_tokens": list(clean.shape),
        "sigma": float(sigma.item()),
        "timestep": int(prepared.timesteps.item()),
        "noisy_latent_max_abs_error": noisy_error,
        "velocity_target_max_abs_error": target_error,
        "clean_reconstruction_max_abs_error": reconstruction_error,
        "loss": float(loss.detach().item()),
        "finite_nonzero_prediction_gradient": bool((prediction.grad != 0).any().item()),
        "elapsed_seconds": round(time.perf_counter() - started, 4),
        "peak_vram_allocated_bytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0,
        "ram_rss_bytes": int(psutil.Process(os.getpid()).memory_info().rss),
        "scope": "synthetic_still_image_flow_matching_algebra_and_loss; real_transformer_training_not_yet_integrated",
    }
    print(json.dumps(result, separators=(",", ":")))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(json.dumps({"status": "error", "test": "still_image_flow_matching_objective",
                          "error_type": type(error).__name__, "error": str(error)[:240]},
                         separators=(",", ":")))
        raise SystemExit(1)
