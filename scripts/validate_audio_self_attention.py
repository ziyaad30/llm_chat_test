"""Real-Sulphur audio self-attention forward/backward integration runner. Read TODO.md and dev_notes.md."""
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
from trainer.audio_attention import (
    WIDTH, HEADS, HEAD_DIM, GGUFAudioSelfAttention,
    make_audio_position_bounds, make_audio_split_rope, apply_audio_split_rope,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GGUF = ROOT / "models" / "diffusion_models" / "sulphur-2-distilled-Q4_K_M.gguf"
DOCUMENTED_GGUF = Path(r"C:\Users\User\PycharmProjects\pythonProject\models\diffusion_models\sulphur-2-distilled-Q4_K_M.gguf")


def emit(stage: str, **values):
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


def dense_linear(store, name, x):
    source = store.tensor(name)
    weight = source.dequantize("cpu")
    bias = source.dequantize_bias("cpu")
    weight_device = weight.to(device=x.device, dtype=x.dtype)
    bias_device = None if bias is None else bias.to(device=x.device, dtype=x.dtype)
    del source, weight, bias
    output = F.linear(x, weight_device, bias_device)
    del weight_device, bias_device
    return output


@torch.no_grad()
def dense_reference(store, block, hidden, bounds, q_norm, k_norm, has_gate):
    prefix = f"transformer_blocks.{block}.audio_attn1."
    q = dense_linear(store, prefix + "to_q.weight", hidden)
    k = dense_linear(store, prefix + "to_k.weight", hidden)
    v = dense_linear(store, prefix + "to_v.weight", hidden)
    q = F.rms_norm(q, (WIDTH,), weight=q_norm.to(q.dtype), eps=1e-6)
    k = F.rms_norm(k, (WIDTH,), weight=k_norm.to(k.dtype), eps=1e-6)
    batch, tokens, _ = q.shape
    q = q.view(batch, tokens, HEADS, HEAD_DIM).transpose(1, 2)
    k = k.view(batch, tokens, HEADS, HEAD_DIM).transpose(1, 2)
    v = v.view(batch, tokens, HEADS, HEAD_DIM).transpose(1, 2)
    frequencies = make_audio_split_rope(bounds, dtype=q.dtype)
    q = apply_audio_split_rope(q, frequencies)
    k = apply_audio_split_rope(k, frequencies)
    attended = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
    attended = attended.transpose(1, 2).contiguous().view(batch, tokens, WIDTH)
    if has_gate:
        gate = dense_linear(store, prefix + "to_gate_logits.weight", hidden)
        gate = gate.view(batch, tokens, HEADS)
        attended = attended.view(batch, tokens, HEADS, HEAD_DIM)
        attended = (attended * (2.0 * torch.sigmoid(gate).unsqueeze(-1))).reshape(batch, tokens, WIDTH)
    return dense_linear(store, prefix + "to_out.0.weight", attended)


def main():
    parser = argparse.ArgumentParser(description="Validate real Sulphur audio self-attention LoRA.")
    parser.add_argument("--gguf", type=Path, default=None)
    parser.add_argument("--block", type=int, default=0)
    parser.add_argument("--tokens", type=int, default=8)
    parser.add_argument("--rank", type=int, default=2)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    if not 0 <= args.block < 48 or args.tokens < 1 or args.rank < 1 or not 2 <= args.steps <= 20:
        raise ValueError("invalid_block_tokens_rank_or_steps")
    path = args.gguf or (DEFAULT_GGUF if DEFAULT_GGUF.is_file() else DOCUMENTED_GGUF)
    if not path.is_file():
        raise FileNotFoundError(f"Sulphur GGUF not found: {path}")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")
    device = torch.device("cuda" if args.device == "cuda" or
                          (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    torch.manual_seed(args.seed)
    started = time.perf_counter()
    emit("opening_real_gguf", path=str(path), block=args.block, tokens=args.tokens, device=str(device))
    model = GGUFAudioSelfAttention(path, block=args.block, rank=args.rank,
                                   alpha=float(args.rank), compute_dtype=dtype).to(device)
    emit("audio_attention_weights_ready", gated_attention=model.has_gate,
         projections=["to_q", "to_k", "to_v", "to_out.0"], **memory(device))
    bounds = make_audio_position_bounds(args.tokens, device)
    reference_input = torch.randn((1, args.tokens, WIDTH), device=device, dtype=dtype)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    emit("dense_forward_reference_started", tokens=args.tokens)
    t0 = time.perf_counter()
    reference = dense_reference(model.store, args.block, reference_input, bounds,
                                model.q_norm_weight, model.k_norm_weight, model.has_gate)
    reference_seconds = time.perf_counter() - t0
    emit("dense_forward_reference_complete", seconds=round(reference_seconds, 4), **memory(device))
    t0 = time.perf_counter()
    actual = model(reference_input, bounds)
    forward_seconds = time.perf_counter() - t0
    max_abs = float((actual.float() - reference.float()).abs().max().item())
    torch.testing.assert_close(actual.float(), reference.float(), rtol=2e-3, atol=2e-3)
    emit("real_audio_attention_forward_parity_passed",
         max_abs_error=max_abs, seconds=round(forward_seconds, 4), **memory(device))
    del actual, reference, reference_input

    layers = {name: getattr(model, name) for name in ("to_q", "to_k", "to_v", "to_out", "to_gate")
              if getattr(model, name) is not None}
    trainable = {f"{name}.{factor}": parameter
                 for name, layer in layers.items()
                 for factor, parameter in (("A", layer.lora_A.weight), ("B", layer.lora_B.weight))}
    optimizer = torch.optim.Adam(list(trainable.values()), lr=1e-3)
    initial = {name: parameter.detach().clone() for name, parameter in trainable.items()}
    losses, step_times = [], []
    peak_ram = memory(device)["ram_rss_bytes"]
    peak_vram = 0
    emit("audio_attention_training_started", steps=args.steps,
         trainable_parameters=sum(p.numel() for p in trainable.values()))
    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        hidden = torch.randn((1, args.tokens, WIDTH), device=device,
                             dtype=dtype, requires_grad=True)
        t0 = time.perf_counter()
        output = model(hidden, bounds)
        loss = output.float().square().mean()
        if not torch.isfinite(loss):
            raise RuntimeError(f"non_finite_loss_at_step_{step}")
        loss.backward()
        if hidden.grad is None or not torch.isfinite(hidden.grad).all():
            raise RuntimeError(f"invalid_input_gradient_at_step_{step}")
        if any(p.grad is None or not torch.isfinite(p.grad).all() for p in trainable.values()):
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

    changes = {name: float((parameter.detach() - initial[name]).abs().max().item())
               for name, parameter in trainable.items()}
    unchanged = [name for name, value in changes.items() if value == 0.0]
    if unchanged:
        raise RuntimeError("optimizer_did_not_update:" + ",".join(unchanged))
    del initial, optimizer, trainable, layers, bounds
    has_gate = model.has_gate
    model.close()
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    final_memory = memory(device)
    result = {
        "status": "ok", "test": "real_sulphur_audio_self_attention_lora",
        "gguf_path": str(path), "block": args.block, "tokens": args.tokens,
        "projections": ["to_q", "to_k", "to_v", "to_out.0"],
        "gated_attention": has_gate, "attention": "32_heads_x_64",
        "device": str(device), "compute_dtype": str(dtype), "rank": args.rank,
        "optimizer_steps": args.steps, "dense_reference_seconds": round(reference_seconds, 4),
        "forward_seconds": round(forward_seconds, 4), "forward_max_abs_error": max_abs,
        "step_losses": losses, "step_seconds": step_times,
        "max_lora_parameter_changes": changes, "peak_ram_rss_bytes": peak_ram,
        "peak_vram_allocated_bytes": peak_vram, "final_memory": final_memory,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    print(json.dumps(result, separators=(",", ":")))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(json.dumps({"status": "error", "test": "real_sulphur_audio_self_attention_lora",
                          "error_type": type(exc).__name__, "error": str(exc)[:240]},
                         separators=(",", ":")))
        raise SystemExit(1)
