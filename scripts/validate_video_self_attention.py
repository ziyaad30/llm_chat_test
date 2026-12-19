"""Real-GGUF attention integration runner. Read TODO.md and dev_notes.md before edits."""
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
import torch.nn.functional as F

from trainer.gguf import GGUFLinearStore
from trainer.video_attention import (
    WIDTH, HEADS, HEAD_DIM, GGUFVideoSelfAttention,
    make_split_rope, make_video_position_grid, apply_split_rope,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GGUF = ROOT / "models" / "diffusion_models" / "sulphur-2-distilled-Q4_K_M.gguf"
DOCUMENTED_GGUF = Path(
    r"C:\Users\User\PycharmProjects\pythonProject\models\diffusion_models\sulphur-2-distilled-Q4_K_M.gguf"
)


def emit(stage: str, **values) -> None:
    print(json.dumps({"event": "progress", "stage": stage, **values},
                     separators=(",", ":")), file=sys.stderr, flush=True)


def memory(device: torch.device) -> dict:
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


def dense_linear(store: GGUFLinearStore, name: str, x: torch.Tensor) -> torch.Tensor:
    source = store.tensor(name)
    weight = source.dequantize("cpu")
    bias = source.dequantize_bias("cpu")
    weight_device = weight.to(device=x.device, dtype=x.dtype)
    bias_device = None if bias is None else bias.to(device=x.device, dtype=x.dtype)
    del source, weight, bias
    result = F.linear(x, weight_device, bias_device)
    del weight_device, bias_device
    return result


@torch.no_grad()
def dense_attention_reference(
    store: GGUFLinearStore,
    block: int,
    hidden: torch.Tensor,
    position_bounds: torch.Tensor,
    q_norm: torch.Tensor,
    k_norm: torch.Tensor,
    has_gate: bool,
) -> torch.Tensor:
    prefix = f"transformer_blocks.{block}.attn1."
    q = dense_linear(store, prefix + "to_q.weight", hidden)
    k = dense_linear(store, prefix + "to_k.weight", hidden)
    v = dense_linear(store, prefix + "to_v.weight", hidden)
    q = F.rms_norm(q, (WIDTH,), weight=q_norm.to(dtype=q.dtype), eps=1e-5)
    k = F.rms_norm(k, (WIDTH,), weight=k_norm.to(dtype=k.dtype), eps=1e-5)
    batch, tokens, _ = q.shape
    q = q.view(batch, tokens, HEADS, HEAD_DIM).transpose(1, 2)
    k = k.view(batch, tokens, HEADS, HEAD_DIM).transpose(1, 2)
    v = v.view(batch, tokens, HEADS, HEAD_DIM).transpose(1, 2)
    frequencies = make_split_rope(position_bounds, dtype=q.dtype)
    q = apply_split_rope(q, frequencies)
    k = apply_split_rope(k, frequencies)
    attended = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
    attended = attended.transpose(1, 2).contiguous().view(batch, tokens, WIDTH)
    if has_gate:
        gate = dense_linear(store, prefix + "to_gate_logits.weight", hidden)
        # Sulphur's gate emits one scalar per head.
        gate = gate.view(batch, tokens, HEADS)
        attended = attended.view(batch, tokens, HEADS, HEAD_DIM)
        attended = (attended * (2.0 * torch.sigmoid(gate).unsqueeze(-1))).reshape(batch, tokens, WIDTH)
    return dense_linear(store, prefix + "to_out.0.weight", attended)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Real Sulphur GGUF video self-attention forward/backward and LoRA integration test."
    )
    parser.add_argument("--gguf", type=Path, default=None)
    parser.add_argument("--block", type=int, default=0)
    parser.add_argument("--rank", type=int, default=2)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--frames", type=int, default=1)
    parser.add_argument("--latent-height", type=int, default=2)
    parser.add_argument("--latent-width", type=int, default=2)
    parser.add_argument("--fps", type=float, default=24.0)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    if args.block < 0 or args.block >= 48:
        raise ValueError("--block must be in [0,47].")
    if args.rank < 1 or args.steps < 2 or args.steps > 20:
        raise ValueError("--rank must be positive and --steps must be in [2,20].")
    if min(args.frames, args.latent_height, args.latent_width) <= 0 or args.fps <= 0:
        raise ValueError("video geometry and fps must be positive.")

    path = args.gguf or (DEFAULT_GGUF if DEFAULT_GGUF.is_file() else DOCUMENTED_GGUF)
    if not path.is_file():
        raise FileNotFoundError(f"Sulphur GGUF not found: {path}")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")
    device = torch.device(
        "cuda" if args.device == "cuda" or
        (args.device == "auto" and torch.cuda.is_available()) else "cpu"
    )
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    tokens = args.frames * args.latent_height * args.latent_width
    torch.manual_seed(args.seed)
    started = time.perf_counter()
    emit("opening_real_gguf", path=str(path), block=args.block, device=str(device))

    model = GGUFVideoSelfAttention(
        path, block=args.block, rank=args.rank, alpha=float(args.rank),
        compute_dtype=dtype,
    ).to(device)
    emit("attention_weights_ready", projections=["to_q", "to_k", "to_v", "to_out.0"],
         gated_attention=model.has_gate, rank=args.rank, **memory(device))

    position_bounds = make_video_position_grid(
        args.frames, args.latent_height, args.latent_width,
        fps=args.fps, device=device,
    )
    reference_input = torch.randn((1, tokens, WIDTH), device=device, dtype=dtype)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    emit("dense_forward_reference_started", tokens=tokens)
    t0 = time.perf_counter()
    reference = dense_attention_reference(
        model.store, args.block, reference_input, position_bounds,
        model.q_norm_weight, model.k_norm_weight, model.has_gate,
    )
    dense_reference_seconds = time.perf_counter() - t0
    emit("dense_forward_reference_complete",
         seconds=round(dense_reference_seconds, 4), **memory(device))

    t0 = time.perf_counter()
    actual = model(reference_input, position_bounds)
    forward_seconds = time.perf_counter() - t0
    max_abs = float((actual.float() - reference.float()).abs().max().item())
    torch.testing.assert_close(actual.float(), reference.float(), rtol=2e-3, atol=2e-3)
    emit("real_attention_forward_parity_passed",
         max_abs_error=max_abs, seconds=round(forward_seconds, 4), **memory(device))
    del actual, reference, reference_input

    has_gate = model.has_gate
    trainable = {
        f"{layer_name}.{factor}": parameter
        for layer_name in ("to_q", "to_k", "to_v", "to_out", "to_gate")
        if (layer := getattr(model, layer_name)) is not None
        for factor, parameter in (("A", layer.lora_A.weight), ("B", layer.lora_B.weight))
    }
    if not trainable:
        raise RuntimeError("no_lora_parameters_found")
    optimizer = torch.optim.Adam(list(trainable.values()), lr=1e-3)
    initial = {name: parameter.detach().clone() for name, parameter in trainable.items()}
    losses = []
    step_times = []
    peak_ram = memory(device)["ram_rss_bytes"]
    peak_vram = 0
    emit("attention_training_started", steps=args.steps, trainable_parameters=sum(p.numel() for p in trainable.values()))
    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        hidden = torch.randn((1, tokens, WIDTH), device=device,
                             dtype=dtype, requires_grad=True)
        t0 = time.perf_counter()
        output = model(hidden, position_bounds)
        loss = output.float().square().mean()
        if not torch.isfinite(loss):
            raise RuntimeError(f"non_finite_loss_at_step_{step}")
        loss.backward()
        if hidden.grad is None or not torch.isfinite(hidden.grad).all():
            raise RuntimeError(f"invalid_input_gradient_at_step_{step}")
        if any(p.grad is None or not torch.isfinite(p.grad).all()
               for p in trainable.values()):
            raise RuntimeError(f"invalid_lora_gradient_at_step_{step}")
        optimizer.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        duration = time.perf_counter() - t0
        losses.append(float(loss.detach().item()))
        step_times.append(round(duration, 4))
        stats = memory(device)
        peak_ram = max(peak_ram, stats["ram_rss_bytes"])
        peak_vram = max(peak_vram, stats.get("vram_peak_allocated_bytes", 0))
        emit("block_progress", block=args.block, step=step, total_steps=args.steps,
             loss=losses[-1], seconds=step_times[-1], **stats)
        del hidden, output, loss

    changes = {
        name: float((parameter.detach() - initial[name]).abs().max().item())
        for name, parameter in trainable.items()
    }
    unchanged = [name for name, value in changes.items() if value == 0.0]
    if unchanged:
        raise RuntimeError("optimizer_did_not_update:" + ",".join(unchanged))
    if not all(torch.isfinite(torch.tensor(value)) for value in changes.values()):
        raise RuntimeError("non_finite_lora_parameter_change")

    del initial, optimizer, trainable, position_bounds
    model.close()
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    final_memory = memory(device)
    result = {
        "status": "ok",
        "test": "real_sulphur_video_self_attention_lora",
        "gguf_path": str(path),
        "block": args.block,
        "tokens": tokens,
        "position_geometry": [args.frames, args.latent_height, args.latent_width],
        "projections": ["to_q", "to_k", "to_v", "to_out.0"],
        "gated_attention": has_gate,
        "attention": "32_heads_x_128",
        "device": str(device),
        "compute_dtype": str(dtype),
        "rank": args.rank,
        "optimizer_steps": args.steps,
        "dense_reference_seconds": round(dense_reference_seconds, 4),
        "forward_seconds": round(forward_seconds, 4),
        "forward_max_abs_error": max_abs,
        "step_losses": losses,
        "step_seconds": step_times,
        "max_lora_parameter_changes": changes,
        "peak_ram_rss_bytes": peak_ram,
        "peak_vram_allocated_bytes": peak_vram,
        "final_memory": final_memory,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    print(json.dumps(result, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(json.dumps({
            "status": "error",
            "test": "real_sulphur_video_self_attention_lora",
            "error_type": type(exc).__name__,
            "error": str(exc)[:240],
        }, separators=(",", ":")))
        raise SystemExit(1)
