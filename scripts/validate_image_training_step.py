"""Real-GGUF still-image LoRA training-step integration check.
Read TODO.md and dev_notes.md before changing this runner.
"""
from __future__ import annotations

import argparse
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

DEFAULT_GGUF = ROOT / "models" / "diffusion_models" / "sulphur-2-distilled-Q4_K_M.gguf"
DOCUMENTED_GGUF = Path(r"C:\Users\User\PycharmProjects\pythonProject\models\diffusion_models\sulphur-2-distilled-Q4_K_M.gguf")

from trainer.image_training_step import run_still_image_training_step
from trainer.image_text_conditioning import encode_video_prompt_v23
from trainer.video_output_head import GGUFVideoOutputHead
from trainer.video_streaming import StreamingVideoLoRABank


def load_tensor(path: str | None, key: str | None = None):
    if path is None:
        return None
    value = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(value, dict):
        if key is not None and key in value:
            value = value[key]
        elif len(value) == 1:
            value = next(iter(value.values()))
        else:
            raise ValueError(f"tensor_file_requires_key:{key}")
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"file_does_not_contain_tensor:{path}")
    return value


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gguf", type=Path, default=None, help="Optional explicit Sulphur GGUF path.")
    parser.add_argument("--latent", help="Optional cached image latent .pt: [1,128,1,H/32,W/32], CPU FP32.")
    parser.add_argument("--text-context", help="Optional already-projected frozen text context .pt: [1,K,4096].")
    parser.add_argument("--prompt", help="Run real Gemma capture and LTX-2.3 video connector for this caption instead of loading --text-context.")
    parser.add_argument("--blocks", nargs="+", type=int, default=[0])
    parser.add_argument("--rank", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--context-tokens", type=int, default=16)
    parser.add_argument("--trim-interval", type=int, default=7)
    args = parser.parse_args()

    gguf_path = args.gguf or (DEFAULT_GGUF if DEFAULT_GGUF.is_file() else DOCUMENTED_GGUF)
    if not gguf_path.is_file():
        raise FileNotFoundError(f"Sulphur GGUF not found: {gguf_path}")

    device = torch.device("cuda")
    if not torch.cuda.is_available():
        raise RuntimeError("cuda_required")
    torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()

    latent = load_tensor(args.latent)
    if latent is None:
        latent = torch.randn((1, 128, 1, 1, 2), dtype=torch.float32)
    if latent.device.type != "cpu":
        latent = latent.cpu()
    if args.prompt and args.text_context:
        raise ValueError("--prompt and --text-context are mutually exclusive")
    text_context = None if args.prompt else load_tensor(args.text_context, "text_context")
    if text_context is None and not args.prompt:
        text_context = torch.randn((1, args.context_tokens, 4096), dtype=torch.float32)
    if text_context is not None and text_context.device.type != "cpu":
        text_context = text_context.cpu()

    # Two spatial tokens avoid degenerate one-token self-attention gradients.
    def progress(stage, *values, **fields):
        if stage == "block_reload":
            block_id, completed, total, phase, reload_total = values
            print(json.dumps({
                "event": "block_progress", "stage": phase, "block_id": block_id,
                "completed": completed, "total": total,
                "percent": round(100.0 * completed / max(1, total), 2),
                "reload_calls_total": reload_total,
                "ram_rss_bytes": int(psutil.Process(os.getpid()).memory_info().rss),
                "vram_allocated_bytes": int(torch.cuda.memory_allocated(device)),
                "vram_reserved_bytes": int(torch.cuda.memory_reserved(device)),
            }, separators=(",", ":")), flush=True)
        elif stage == "working_set_trim":
            block_id, count, interval, phase, before, after = values
            print(json.dumps({
                "event": "block_progress", "stage": "working_set_trim",
                "block_id": block_id, "trim_events": count, "trim_interval": interval,
                "phase": phase, "rss_before_trim_bytes": before,
                "rss_after_trim_bytes": after, "rss_released_bytes": max(0, before-after),
                "ram_rss_bytes": int(psutil.Process(os.getpid()).memory_info().rss),
                "vram_allocated_bytes": int(torch.cuda.memory_allocated(device)),
            }, separators=(",", ":")), flush=True)
        else:
            print(json.dumps({"event": "block_progress", "stage": stage,
                              **fields,
                              "ram_rss_bytes": int(psutil.Process(os.getpid()).memory_info().rss),
                              "vram_allocated_bytes": int(torch.cuda.memory_allocated(device)),
                              "vram_reserved_bytes": int(torch.cuda.memory_reserved(device))},
                             separators=(",", ":")), flush=True)

    if args.prompt:
        text_context = encode_video_prompt_v23(args.prompt, gguf_path=gguf_path,
                                               progress_callback=progress)
        text_context = text_context.detach().to(device="cpu", dtype=torch.float32)
    assert text_context is not None

    bank = StreamingVideoLoRABank(
        gguf_path, block_ids=args.blocks, rank=args.rank, alpha=float(args.rank),
        compute_dtype=torch.float16, progress_callback=progress,
        trim_interval=args.trim_interval,
    )
    output_head = GGUFVideoOutputHead(gguf_path, device=device, compute_dtype=torch.float16)
    parameters = list(bank.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=0.0)
    before = [parameter.detach().clone() for parameter in parameters]

    step_results = []
    for step_index in range(2):
        result = run_still_image_training_step(
            gguf_path=gguf_path, image_latent=latent,
            projected_text_context=text_context,
            bank=bank, optimizer=optimizer, output_head=output_head,
            device=device, block_ids=args.blocks, progress_callback=progress,
        )
        gradients_finite = all(
            parameter.grad is not None and bool(torch.isfinite(parameter.grad).all().item())
            for parameter in parameters
        )
        gradients_nonzero = sum(
            int(bool((parameter.grad != 0).any().item()))
            for parameter in parameters if parameter.grad is not None
        )
        if not gradients_finite:
            raise RuntimeError("lora_gradients_missing_or_nonfinite")
        step_results.append({
            "step": step_index + 1, "loss": result.loss, "sigma": result.sigma,
            "timestep": result.timestep, "token_count": result.token_count,
            "forward_seconds": round(result.forward_seconds, 4),
            "backward_seconds": round(result.backward_seconds, 4),
            "optimizer_seconds": round(result.optimizer_seconds, 4),
            "finite_grad_parameter_tensors": len(parameters),
            "nonzero_grad_parameter_tensors": gradients_nonzero,
        })

    updated = sum(
        int(not torch.equal(old, parameter.detach()))
        for old, parameter in zip(before, parameters)
    )
    if updated != len(parameters):
        raise RuntimeError(f"not_all_lora_tensors_updated:{updated}/{len(parameters)}")
    torch.cuda.synchronize(device)
    result = {
        "status": "ok", "test": "real_gguf_still_image_training_step",
        "gguf_path": str(gguf_path.resolve()), "blocks": args.blocks,
        "latent_shape": list(latent.shape), "text_context_shape": list(text_context.shape),
        "text_context_source": "real_gemma_video_connector" if args.prompt else ("cached_projected_tensor" if args.text_context else "synthetic"),
        "timestep_conditioning_source": "real_gguf_adaln_single",
        "device": str(device), "compute_dtype": "torch.float16",
        "trainable_parameters": sum(parameter.numel() for parameter in parameters),
        "optimizer_parameter_tensors": len(parameters), "updated_parameter_tensors": updated,
        "steps": step_results, "reload_calls_forward_and_backward": bank.reload_calls,
        "working_set_trim_interval": args.trim_interval, "working_set_trim_events": bank.trim_events,
        "peak_vram_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
        "vram_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
        "ram_rss_bytes": int(psutil.Process(os.getpid()).memory_info().rss),
        "elapsed_seconds": round(time.perf_counter() - started, 4),
        "scope": "real_gguf_patchify_adaln_video_blocks_output_head_flow_loss_and_lora_optimizer; " + ("live_gemma_capture_and_video_connector" if args.prompt else "cached_or_synthetic_text_context"),
    }
    print(json.dumps(result, separators=(",", ":")))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(json.dumps({"status": "error", "test": "real_gguf_still_image_training_step",
                          "error_type": type(error).__name__, "error": str(error)[:240]},
                         separators=(",", ":")))
        raise SystemExit(1)
