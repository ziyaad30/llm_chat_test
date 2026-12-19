"""Real-Sulphur video text-cross-attention forward/backward integration runner. Read TODO.md and dev_notes.md."""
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
from trainer.video_cross_attention import (
    WIDTH, HEADS, HEAD_DIM, GGUFVideoTextCrossAttention,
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
def dense_cross_attention_reference(
    store: GGUFLinearStore,
    block: int,
    video_hidden: torch.Tensor,
    text_context: torch.Tensor,
    q_norm: torch.Tensor,
    k_norm: torch.Tensor,
    has_gate: bool,
) -> torch.Tensor:
    prefix = f"transformer_blocks.{block}.attn2."
    query = dense_linear(store, prefix + "to_q.weight", video_hidden)
    key = dense_linear(store, prefix + "to_k.weight", text_context)
    value = dense_linear(store, prefix + "to_v.weight", text_context)
    query = F.rms_norm(query, (WIDTH,), weight=q_norm.to(query.dtype), eps=1e-6)
    key = F.rms_norm(key, (WIDTH,), weight=k_norm.to(key.dtype), eps=1e-6)
    batch, query_tokens, _ = query.shape
    context_tokens = text_context.shape[1]
    query = query.view(batch, query_tokens, HEADS, HEAD_DIM).transpose(1, 2)
    key = key.view(batch, context_tokens, HEADS, HEAD_DIM).transpose(1, 2)
    value = value.view(batch, context_tokens, HEADS, HEAD_DIM).transpose(1, 2)
    attended = F.scaled_dot_product_attention(
        query, key, value, dropout_p=0.0, is_causal=False
    )
    attended = attended.transpose(1, 2).contiguous().view(batch, query_tokens, WIDTH)
    if has_gate:
        gate = dense_linear(store, prefix + "to_gate_logits.weight", video_hidden)
        gate = gate.view(batch, query_tokens, HEADS)
        attended = attended.view(batch, query_tokens, HEADS, HEAD_DIM)
        attended = (
            attended * (2.0 * torch.sigmoid(gate).unsqueeze(-1))
        ).reshape(batch, query_tokens, WIDTH)
    return dense_linear(store, prefix + "to_out.0.weight", attended)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Real Sulphur GGUF video text-cross-attention forward/backward and LoRA integration test."
    )
    parser.add_argument("--gguf", type=Path, default=None)
    parser.add_argument("--block", type=int, default=0)
    parser.add_argument("--query-tokens", type=int, default=8)
    parser.add_argument("--context-tokens", type=int, default=1024)
    parser.add_argument("--rank", type=int, default=2)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    if not 0 <= args.block < 48:
        raise ValueError("--block must be in [0,47].")
    if min(args.query_tokens, args.context_tokens, args.rank) <= 0 or not 2 <= args.steps <= 20:
        raise ValueError("positive token/rank values and 2..20 optimizer steps required.")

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
    torch.manual_seed(args.seed)
    started = time.perf_counter()
    emit("opening_real_gguf", path=str(path), block=args.block,
         query_tokens=args.query_tokens, context_tokens=args.context_tokens, device=str(device))

    model = GGUFVideoTextCrossAttention(
        path, block=args.block, rank=args.rank, alpha=float(args.rank),
        compute_dtype=dtype,
    ).to(device)
    emit("cross_attention_weights_ready",
         projections=["to_q", "to_k", "to_v", "to_out.0"],
         gated_attention=model.has_gate, rank=args.rank, **memory(device))

    reference_video = torch.randn((1, args.query_tokens, WIDTH), device=device, dtype=dtype)
    reference_context = torch.randn((1, args.context_tokens, WIDTH), device=device, dtype=dtype)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    emit("dense_forward_reference_started")
    t0 = time.perf_counter()
    reference = dense_cross_attention_reference(
        model.store, args.block, reference_video, reference_context,
        model.q_norm_weight, model.k_norm_weight, model.has_gate,
    )
    dense_reference_seconds = time.perf_counter() - t0
    emit("dense_forward_reference_complete",
         seconds=round(dense_reference_seconds, 4), **memory(device))

    t0 = time.perf_counter()
    actual = model(reference_video, reference_context)
    forward_seconds = time.perf_counter() - t0
    max_abs = float((actual.float() - reference.float()).abs().max().item())
    torch.testing.assert_close(actual.float(), reference.float(), rtol=2e-3, atol=2e-3)
    emit("real_cross_attention_forward_parity_passed",
         max_abs_error=max_abs, seconds=round(forward_seconds, 4), **memory(device))
    del actual, reference, reference_video, reference_context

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
    losses, step_times = [], []
    peak_ram = memory(device)["ram_rss_bytes"]
    peak_vram = 0
    emit("video_text_cross_attention_training_started", steps=args.steps,
         trainable_parameters=sum(p.numel() for p in trainable.values()))
    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        video_hidden = torch.randn(
            (1, args.query_tokens, WIDTH), device=device, dtype=dtype, requires_grad=True
        )
        text_context = torch.randn(
            (1, args.context_tokens, WIDTH), device=device, dtype=dtype, requires_grad=True
        )
        t0 = time.perf_counter()
        output = model(video_hidden, text_context)
        loss = output.float().square().mean()
        if not torch.isfinite(loss):
            raise RuntimeError(f"non_finite_loss_at_step_{step}")
        loss.backward()
        if video_hidden.grad is None or not torch.isfinite(video_hidden.grad).all():
            raise RuntimeError(f"invalid_video_input_gradient_at_step_{step}")
        if text_context.grad is None or not torch.isfinite(text_context.grad).all():
            raise RuntimeError(f"invalid_text_context_gradient_at_step_{step}")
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
        del video_hidden, text_context, output, loss

    changes = {
        name: float((parameter.detach() - initial[name]).abs().max().item())
        for name, parameter in trainable.items()
    }
    unchanged = [name for name, value in changes.items() if value == 0.0]
    if unchanged:
        raise RuntimeError("optimizer_did_not_update:" + ",".join(unchanged))
    if not all(torch.isfinite(torch.tensor(value)) for value in changes.values()):
        raise RuntimeError("non_finite_lora_parameter_change")

    has_gate = model.has_gate
    del initial, optimizer, trainable
    model.close()
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    final_memory = memory(device)
    result = {
        "status": "ok",
        "test": "real_sulphur_video_text_cross_attention_lora",
        "gguf_path": str(path),
        "block": args.block,
        "query_tokens": args.query_tokens,
        "context_tokens": args.context_tokens,
        "projections": ["to_q", "to_k", "to_v", "to_out.0"],
        "gated_attention": has_gate,
        "attention": "32_heads_x_128",
        "rope_applied": False,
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
            "test": "real_sulphur_video_text_cross_attention_lora",
            "error_type": type(exc).__name__,
            "error": str(exc)[:240],
        }, separators=(",", ":")))
        raise SystemExit(1)
