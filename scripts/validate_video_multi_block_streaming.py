"""All-48-block real-GGUF streamed checkpoint/backward integration test. Read TODO.md/dev_notes.md."""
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

# Make the repository root importable when this file is launched by absolute path
# from any working directory (including Windows Desktop/test folders).
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from trainer.video_attention import WIDTH, make_video_position_grid
from trainer.video_streaming import StreamingVideoLoRABank

DEFAULT_GGUF = ROOT / "models" / "diffusion_models" / "sulphur-2-distilled-Q4_K_M.gguf"
DOCUMENTED_GGUF = Path(r"C:\Users\User\PycharmProjects\pythonProject\models\diffusion_models\sulphur-2-distilled-Q4_K_M.gguf")


def emit(stage: str, device: torch.device, **fields):
    data = {"event": "block_progress", "stage": stage, **fields,
            "ram_rss_bytes": int(psutil.Process(os.getpid()).memory_info().rss)}
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        data.update({
            "vram_allocated_bytes": int(torch.cuda.memory_allocated(device)),
            "vram_reserved_bytes": int(torch.cuda.memory_reserved(device)),
            "vram_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
            "vram_free_bytes": int(torch.cuda.mem_get_info(device)[0]),
        })
    print(json.dumps(data, separators=(",", ":")), file=sys.stderr, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gguf", type=Path, default=None)
    parser.add_argument("--blocks", type=int, nargs="+", default=list(range(48)),
                        help="block IDs; defaults to the complete 48-block video stack")
    parser.add_argument("--frames", type=int, default=2)
    parser.add_argument("--latent-height", type=int, default=2)
    parser.add_argument("--latent-width", type=int, default=2)
    parser.add_argument("--context-tokens", type=int, default=1024)
    parser.add_argument("--rank", type=int, default=2)
    parser.add_argument("--trim-interval", type=int, default=7,
                        help="trim process working set after this many completed blocks")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--seed", type=int, default=913)
    args = parser.parse_args()

    path = args.gguf or (DEFAULT_GGUF if DEFAULT_GGUF.is_file() else DOCUMENTED_GGUF)
    if not path.is_file():
        raise FileNotFoundError(path)
    if len(args.blocks) < 2 or len(set(args.blocks)) != len(args.blocks):
        raise ValueError("at_least_two_unique_blocks_required")
    if any(b < 0 or b >= 48 for b in args.blocks):
        raise ValueError("block_id_out_of_range")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA_requested_but_unavailable")
    device = torch.device("cuda" if args.device == "cuda" or
                          (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    tokens = args.frames * args.latent_height * args.latent_width
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    started = time.perf_counter()
    emit("cpu_lora_bank_initialization_started", device, blocks=args.blocks)
    def on_progress(stage: str, block_id: int, completed: int, total: int,
                    *details) -> None:
        fields = {"block_id": block_id, "completed": completed, "total": total}
        if stage == "working_set_trim":
            trim_stage, before, after = details
            fields.update({"trim_stage": trim_stage, "rss_before_trim_bytes": before,
                           "rss_after_trim_bytes": after,
                           "rss_released_bytes": max(0, before - after)})
        elif stage == "block_reload":
            phase, total_reload_calls = details
            fields.update({
                "phase": phase,
                "reload_calls_total": total_reload_calls,
                "progress_percent": round(100.0 * completed / max(total, 1), 1),
            })
        else:
            fields["progress_percent"] = round(100.0 * completed / max(total, 1), 1)
        emit(stage, device, **fields)

    bank = StreamingVideoLoRABank(
        path, block_ids=args.blocks, rank=args.rank, alpha=float(args.rank),
        compute_dtype=dtype, progress_callback=on_progress,
        trim_interval=args.trim_interval,
    )
    parameters = list(bank.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=1e-4)
    emit("cpu_lora_bank_initialized", device,
         trainable_parameters=sum(p.numel() for p in parameters),
         persistent_parameter_device="cpu", **{"blocks": args.blocks})

    bounds = make_video_position_grid(
        args.frames, args.latent_height, args.latent_width, fps=24.0, device=device
    )
    video = torch.randn((1, tokens, WIDTH), device=device, dtype=dtype, requires_grad=True)
    context = torch.randn((1, args.context_tokens, WIDTH), device=device,
                          dtype=dtype, requires_grad=True)
    modulation = (torch.randn((1, tokens, 9, WIDTH), device=device,
                              dtype=dtype) * 0.01).requires_grad_(True)

    optimizer.zero_grad(set_to_none=True)
    bank.zero_grad(set_to_none=True)
    emit("streamed_forward_started", device, blocks=args.blocks, video_tokens=tokens)
    forward_started = time.perf_counter()
    output = bank(video, context, modulation, bounds)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    forward_seconds = time.perf_counter() - forward_started
    emit("streamed_forward_complete", device, reload_calls=bank.reload_calls,
         seconds=round(forward_seconds, 4))

    loss = output.float().square().mean()
    backward_started = time.perf_counter()
    bank.begin_backward_recompute()
    loss.backward()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    backward_seconds = time.perf_counter() - backward_started
    emit("reverse_order_recompute_backward_complete", device,
         reload_calls=bank.reload_calls, seconds=round(backward_seconds, 4))

    loss_value = float(loss.detach())
    gradients = [p.grad for p in parameters]
    if not gradients or any(g is None or not torch.isfinite(g).all() for g in gradients):
        raise RuntimeError("missing_or_non_finite_streamed_lora_gradient")
    input_gradients_finite = all(
        value.grad is not None and torch.isfinite(value.grad).all()
        for value in (video, context, modulation)
    )
    if not input_gradients_finite:
        raise RuntimeError("missing_or_non_finite_streamed_input_gradient")
    before = [p.detach().clone() for p in parameters]
    optimizer.step()
    del gradients, output, loss

    # Zero-initialized LoRA B means A gradients become nonzero after B's first update.
    optimizer.zero_grad(set_to_none=True)
    bank.zero_grad(set_to_none=True)
    video.grad = context.grad = modulation.grad = None
    second_output = bank(video, context, modulation, bounds)
    second_loss = second_output.float().square().mean()
    bank.begin_backward_recompute()
    second_loss.backward()
    if bank.reload_calls < 4 * len(args.blocks):
        raise RuntimeError("checkpoint_reconstruction_not_observed")
    emit("second_streamed_backward_complete", device, reload_calls=bank.reload_calls)
    second_gradients = [p.grad for p in parameters]
    if any(g is None or not torch.isfinite(g).all() or float(g.abs().max()) == 0.0
           for g in second_gradients):
        raise RuntimeError("second_step_lora_gradient_missing_non_finite_or_zero")
    optimizer.step()
    changed = sum(not torch.equal(old, p.detach()) for old, p in zip(before, parameters))
    if changed != len(parameters):
        raise RuntimeError("not_all_streamed_lora_parameters_updated")

    result = {
        "status": "ok",
        "test": "real_sulphur_video_multi_block_streamed_checkpoint",
        "all_48_blocks": len(args.blocks) == 48,
        "gguf_path": str(path),
        "blocks": args.blocks,
        "position_geometry": [args.frames, args.latent_height, args.latent_width],
        "video_tokens": tokens,
        "context_tokens": args.context_tokens,
        "device": str(device),
        "compute_dtype": str(dtype),
        "persistent_lora_master_device": "cpu",
        "trainable_parameters": sum(p.numel() for p in parameters),
        "reload_calls_forward_and_backward": bank.reload_calls,
        "working_set_trim_interval": args.trim_interval,
        "working_set_trim_events": bank.trim_events,
        "minimum_expected_reload_calls": 4 * len(args.blocks),
        "forward_seconds": round(forward_seconds, 4),
        "backward_seconds": round(backward_seconds, 4),
        "elapsed_seconds": round(time.perf_counter() - started, 4),
        "loss": loss_value,
        "second_step_loss": float(second_loss.detach()),
        "input_gradients_finite": input_gradients_finite,
        "second_step_all_lora_gradients_finite_and_nonzero": True,
        "optimizer_updated_parameters": changed,
        "optimizer_parameter_count": len(parameters),
        "peak_vram_allocated_bytes": int(torch.cuda.max_memory_allocated(device))
            if device.type == "cuda" else 0,
        "ram_rss_bytes": int(psutil.Process(os.getpid()).memory_info().rss),
        "scope": ("full_48_block_video_stack" if len(args.blocks) == 48 else "selected_video_blocks")
            + "; tiny_latent_geometry; realistic_sequence_benchmark_pending",
    }
    print(json.dumps(result, separators=(",", ":")))
    del bank, optimizer, parameters, second_output, second_loss, video, context, modulation, bounds
    gc.collect()


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(json.dumps({"status": "error",
                          "test": "real_sulphur_video_multi_block_streamed_checkpoint",
                          "error_type": type(error).__name__, "error": str(error)[:240]},
                         separators=(",", ":")))
        raise SystemExit(1)
