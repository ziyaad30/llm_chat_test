"""Fast one-block, one-frame geometry smoke test. Read TODO.md/dev_notes.md first."""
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

# Support launching this script by absolute path from any working directory.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from trainer.video_attention import WIDTH, make_video_position_grid
from trainer.video_streaming import StreamingVideoLoRABank

DEFAULT_GGUF = ROOT / "models" / "diffusion_models" / "sulphur-2-distilled-Q4_K_M.gguf"
DOCUMENTED_GGUF = Path(
    r"C:\Users\User\PycharmProjects\pythonProject\models\diffusion_models\sulphur-2-distilled-Q4_K_M.gguf"
)


def emit(stage: str, device: torch.device, **fields) -> None:
    event = {
        "event": "block_progress",
        "stage": stage,
        "ram_rss_bytes": int(psutil.Process(os.getpid()).memory_info().rss),
        **fields,
    }
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        event.update({
            "vram_allocated_bytes": int(torch.cuda.memory_allocated(device)),
            "vram_reserved_bytes": int(torch.cuda.memory_reserved(device)),
            "vram_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
            "vram_free_bytes": int(torch.cuda.mem_get_info(device)[0]),
        })
    print(json.dumps(event, separators=(",", ":")), file=sys.stderr, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gguf", type=Path, default=None)
    parser.add_argument("--frames", type=int, default=1)
    parser.add_argument("--latent-height", type=int, default=1)
    parser.add_argument("--latent-width", type=int, default=1)
    parser.add_argument("--context-tokens", type=int, default=16)
    parser.add_argument("--rank", type=int, default=2)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--seed", type=int, default=913)
    args = parser.parse_args()

    if args.frames != 1:
        raise ValueError("this_smoke_test_is_for_one_still_image_frame")
    if min(args.latent_height, args.latent_width, args.context_tokens, args.rank) < 1:
        raise ValueError("geometry_context_and_rank_must_be_positive")

    path = args.gguf or (DEFAULT_GGUF if DEFAULT_GGUF.is_file() else DOCUMENTED_GGUF)
    if not path.is_file():
        raise FileNotFoundError(path)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA_requested_but_unavailable")
    device = torch.device(
        "cuda" if args.device == "cuda" or
        (args.device == "auto" and torch.cuda.is_available()) else "cpu"
    )
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    tokens = args.frames * args.latent_height * args.latent_width
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    started = time.perf_counter()
    emit("one_block_bank_initialization_started", device, block_id=0)
    bank = StreamingVideoLoRABank(
        path, block_ids=[0], rank=args.rank, alpha=float(args.rank),
        compute_dtype=dtype, trim_interval=7,
    )
    parameters = list(bank.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=1e-4)
    emit("one_block_bank_initialized", device, block_id=0,
         trainable_parameters=sum(p.numel() for p in parameters),
         persistent_parameter_device="cpu")

    bounds = make_video_position_grid(
        1, args.latent_height, args.latent_width, fps=24.0, device=device
    )
    video = torch.randn((1, tokens, WIDTH), device=device, dtype=dtype,
                        requires_grad=True)
    context = torch.randn((1, args.context_tokens, WIDTH), device=device,
                          dtype=dtype, requires_grad=True)
    modulation = (torch.randn((1, tokens, 9, WIDTH), device=device,
                              dtype=dtype) * 0.01).requires_grad_(True)

    optimizer.zero_grad(set_to_none=True)
    bank.zero_grad(set_to_none=True)
    emit("single_frame_forward_started", device, block_id=0,
         frames=1, latent_height=args.latent_height,
         latent_width=args.latent_width, video_tokens=tokens)
    forward_started = time.perf_counter()
    output = bank(video, context, modulation, bounds)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    forward_seconds = time.perf_counter() - forward_started
    emit("single_frame_forward_complete", device, block_id=0,
         seconds=round(forward_seconds, 4), reload_calls=bank.reload_calls)

    loss = output.float().square().mean()
    backward_started = time.perf_counter()
    bank.begin_backward_recompute()
    loss.backward()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    backward_seconds = time.perf_counter() - backward_started
    emit("single_frame_backward_complete", device, block_id=0,
         seconds=round(backward_seconds, 4), reload_calls=bank.reload_calls)

    gradients = [p.grad for p in parameters]
    if not gradients or any(g is None or not torch.isfinite(g).all() for g in gradients):
        raise RuntimeError("missing_or_non_finite_lora_gradient")
    nonzero_gradients = sum(bool(torch.count_nonzero(g).item()) for g in gradients)
    if nonzero_gradients == 0:
        raise RuntimeError("all_lora_gradients_are_zero")
    for value in (video, context, modulation):
        if value.grad is None or not torch.isfinite(value.grad).all():
            raise RuntimeError("missing_or_non_finite_input_gradient")

    before = [p.detach().clone() for p in parameters]
    optimizer.step()
    updated = sum(not torch.equal(old, p.detach()) for old, p in zip(before, parameters))
    if updated == 0:
        raise RuntimeError("optimizer_did_not_update_lora_parameters")
    if bank.reload_calls != 2:
        raise RuntimeError(f"expected_two_block_reconstructions_got_{bank.reload_calls}")

    result = {
        "status": "ok",
        "test": "real_sulphur_single_frame_one_block_smoke",
        "gguf_path": str(path),
        "block_ids": [0],
        "frames": 1,
        "latent_geometry": [args.latent_height, args.latent_width],
        "video_tokens": tokens,
        "context_tokens": args.context_tokens,
        "device": str(device),
        "compute_dtype": str(dtype),
        "persistent_lora_master_device": "cpu",
        "trainable_parameters": sum(p.numel() for p in parameters),
        "reload_calls_forward_and_backward": bank.reload_calls,
        "finite_lora_gradient_tensors": len(gradients),
        "nonzero_lora_gradient_tensors": nonzero_gradients,
        "optimizer_updated_parameter_tensors": updated,
        "optimizer_parameter_tensors": len(parameters),
        "forward_seconds": round(forward_seconds, 4),
        "backward_seconds": round(backward_seconds, 4),
        "elapsed_seconds": round(time.perf_counter() - started, 4),
        "loss": float(loss.detach()),
        "peak_vram_allocated_bytes": int(torch.cuda.max_memory_allocated(device))
            if device.type == "cuda" else 0,
        "ram_rss_bytes": int(psutil.Process(os.getpid()).memory_info().rss),
        "scope": "synthetic_single_frame_geometry_and_one_real_video_block; not_image_vae_or_diffusion_objective",
    }
    print(json.dumps(result, separators=(",", ":")))
    bank.close if hasattr(bank, "close") else None
    del bank, optimizer, parameters, output, loss, video, context, modulation, bounds
    gc.collect()


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(json.dumps({
            "status": "error",
            "test": "real_sulphur_single_frame_one_block_smoke",
            "error_type": type(error).__name__,
            "error": str(error)[:240],
        }, separators=(",", ":")))
        raise SystemExit(1)
