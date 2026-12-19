"""Real-GGUF activation-checkpoint recomputation validation. Read TODO.md/dev_notes.md."""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

import psutil
import torch

from trainer.video_attention import WIDTH, make_video_position_grid
from trainer.video_transformer_block import GGUFVideoTransformerBlock
from trainer.video_checkpoint import checkpoint_video_block

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GGUF = ROOT / "models" / "diffusion_models" / "sulphur-2-distilled-Q4_K_M.gguf"
DOCUMENTED_GGUF = Path(r"C:\Users\User\PycharmProjects\pythonProject\models\diffusion_models\sulphur-2-distilled-Q4_K_M.gguf")


def emit(stage, **values):
    print(json.dumps({"event": "progress", "stage": stage, **values},
                     separators=(",", ":")), file=sys.stderr, flush=True)


def memory(device):
    result = {"ram_rss_bytes": int(psutil.Process(os.getpid()).memory_info().rss)}
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        result.update({
            "vram_allocated_bytes": int(torch.cuda.memory_allocated(device)),
            "vram_reserved_bytes": int(torch.cuda.memory_reserved(device)),
            "vram_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
            "vram_free_bytes": int(torch.cuda.mem_get_info(device)[0]),
        })
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gguf", type=Path, default=None)
    ap.add_argument("--block", type=int, default=0)
    ap.add_argument("--frames", type=int, default=2)
    ap.add_argument("--latent-height", type=int, default=2)
    ap.add_argument("--latent-width", type=int, default=2)
    ap.add_argument("--context-tokens", type=int, default=1024)
    ap.add_argument("--rank", type=int, default=2)
    ap.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    ap.add_argument("--seed", type=int, default=812)
    a = ap.parse_args()
    if not 0 <= a.block < 48 or min(a.frames, a.latent_height, a.latent_width,
                                    a.context_tokens, a.rank) <= 0:
        raise ValueError("invalid_block_geometry_context_or_rank")
    path = a.gguf or (DEFAULT_GGUF if DEFAULT_GGUF.is_file() else DOCUMENTED_GGUF)
    if not path.is_file():
        raise FileNotFoundError(path)
    if a.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device("cuda" if a.device == "cuda" or
                          (a.device == "auto" and torch.cuda.is_available()) else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    tokens = a.frames * a.latent_height * a.latent_width
    torch.manual_seed(a.seed)
    model = GGUFVideoTransformerBlock(path, block=a.block, rank=a.rank,
                                      alpha=float(a.rank), compute_dtype=dtype).to(device)
    bounds = make_video_position_grid(a.frames, a.latent_height, a.latent_width,
                                      fps=24.0, device=device)
    params = [p for p in model.parameters() if p.requires_grad]
    emit("real_gguf_video_block_loaded", block=a.block, tokens=tokens,
         trainable_parameters=sum(p.numel() for p in params), **memory(device))

    x0 = torch.randn((1, tokens, WIDTH), device=device, dtype=dtype)
    c0 = torch.randn((1, a.context_tokens, WIDTH), device=device, dtype=dtype)
    m0 = torch.randn((1, tokens, 9, WIDTH), device=device, dtype=dtype) * 0.01

    def run(checkpointed):
        model.zero_grad(set_to_none=True)
        x = x0.detach().clone().requires_grad_(True)
        c = c0.detach().clone().requires_grad_(True)
        mod = m0.detach().clone().requires_grad_(True)
        calls = {"count": 0}
        def counted(*args):
            calls["count"] += 1
            return model(*args)
        t0 = time.perf_counter()
        if checkpointed:
            out = checkpoint_video_block(counted, x, c, mod, bounds)
        else:
            out = counted(x, c, mod, bounds)
        loss = out.float().square().mean()
        loss.backward()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        seconds = time.perf_counter() - t0
        grads = [p.grad.detach().float().clone() for p in params]
        input_grads = [v.grad.detach().float().clone() for v in (x, c, mod)]
        result = {
            "output": out.detach().float().clone(),
            "loss": float(loss.detach().item()),
            "seconds": round(seconds, 4),
            "forward_calls_including_recompute": calls["count"],
            "parameter_grads": grads,
            "input_grads": input_grads,
            "memory": memory(device),
        }
        del x, c, mod, out, loss
        return result

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    emit("ordinary_forward_backward_started")
    ordinary = run(False)
    emit("ordinary_forward_backward_complete", seconds=ordinary["seconds"], **ordinary["memory"])
    emit("checkpointed_forward_backward_started")
    checked = run(True)
    emit("checkpointed_recompute_complete", seconds=checked["seconds"],
         forward_calls_including_recompute=checked["forward_calls_including_recompute"],
         **checked["memory"])

    output_error = float((ordinary["output"] - checked["output"]).abs().max().item())
    input_errors = [float((u-v).abs().max().item())
                    for u, v in zip(ordinary["input_grads"], checked["input_grads"])]
    param_errors = [float((u-v).abs().max().item())
                    for u, v in zip(ordinary["parameter_grads"], checked["parameter_grads"])]
    if output_error > 1e-5 or max(input_errors + param_errors, default=0.0) > 2e-3:
        raise RuntimeError("checkpoint_recompute_gradient_parity_failed")
    if checked["forward_calls_including_recompute"] < 2:
        raise RuntimeError("checkpoint_did_not_recompute_block")
    if any(not torch.isfinite(g).all() for g in checked["parameter_grads"]):
        raise RuntimeError("non_finite_checkpointed_lora_gradient")

    peak = max(ordinary["memory"].get("vram_peak_allocated_bytes", 0),
               checked["memory"].get("vram_peak_allocated_bytes", 0))
    result = {
        "status": "ok",
        "test": "real_sulphur_video_block_activation_checkpoint",
        "gguf_path": str(path), "block": a.block,
        "position_geometry": [a.frames, a.latent_height, a.latent_width],
        "video_tokens": tokens, "context_tokens": a.context_tokens,
        "device": str(device), "compute_dtype": str(dtype),
        "output_max_abs_error": output_error,
        "input_gradient_max_abs_errors": input_errors,
        "lora_gradient_max_abs_error": max(param_errors, default=0.0),
        "ordinary_seconds": ordinary["seconds"],
        "checkpointed_seconds": checked["seconds"],
        "checkpoint_recompute_forward_calls": checked["forward_calls_including_recompute"],
        "ordinary_memory": ordinary["memory"], "checkpointed_memory": checked["memory"],
        "peak_vram_allocated_bytes": peak,
        "checkpointed_lora_gradients_finite": True,
        "scope": "single_block_activation_recompute_only; block_reload_and_48_block_streaming_pending",
    }
    model.close()
    del model, ordinary, checked, params, bounds
    gc.collect()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    print(json.dumps(result, separators=(",", ":")))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(json.dumps({"status": "error",
                          "test": "real_sulphur_video_block_activation_checkpoint",
                          "error_type": type(exc).__name__, "error": str(exc)[:240]},
                         separators=(",", ":")))
        raise SystemExit(1)
