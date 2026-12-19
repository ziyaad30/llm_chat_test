"""Real-GGUF video text-attention block-prefix integration. Read TODO.md and dev_notes.md."""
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
from trainer.video_cross_attention import WIDTH, HEADS, HEAD_DIM
from trainer.video_text_cross_attention_block import GGUFVideoTextCrossAttentionBlock

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GGUF = ROOT / "models" / "diffusion_models" / "sulphur-2-distilled-Q4_K_M.gguf"
DOCUMENTED_GGUF = Path(r"C:\Users\User\PycharmProjects\pythonProject\models\diffusion_models\sulphur-2-distilled-Q4_K_M.gguf")


def emit(stage: str, **values) -> None:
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
    weight = source.dequantize("cpu").to(device=x.device, dtype=x.dtype)
    bias = source.dequantize_bias("cpu")
    if bias is not None:
        bias = bias.to(device=x.device, dtype=x.dtype)
    del source
    return F.linear(x, weight, bias)


@torch.no_grad()
def dense_attention(store, block, query_input, context_input, q_norm, k_norm, has_gate):
    prefix = f"transformer_blocks.{block}.attn2."
    q = dense_linear(store, prefix + "to_q.weight", query_input)
    k = dense_linear(store, prefix + "to_k.weight", context_input)
    v = dense_linear(store, prefix + "to_v.weight", context_input)
    q = F.rms_norm(q, (WIDTH,), weight=q_norm.to(q.dtype), eps=1e-6)
    k = F.rms_norm(k, (WIDTH,), weight=k_norm.to(k.dtype), eps=1e-6)
    b, nq, _ = q.shape
    nk = context_input.shape[1]
    q = q.view(b, nq, HEADS, HEAD_DIM).transpose(1, 2)
    k = k.view(b, nk, HEADS, HEAD_DIM).transpose(1, 2)
    v = v.view(b, nk, HEADS, HEAD_DIM).transpose(1, 2)
    y = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
    y = y.transpose(1, 2).contiguous().view(b, nq, WIDTH)
    if has_gate:
        gate = dense_linear(store, prefix + "to_gate_logits.weight", query_input)
        y = (y.view(b, nq, HEADS, HEAD_DIM) *
             (2.0 * torch.sigmoid(gate.view(b, nq, HEADS)).unsqueeze(-1))).reshape(b, nq, WIDTH)
    return dense_linear(store, prefix + "to_out.0.weight", y)


@torch.no_grad()
def dense_block_reference(model, block, hidden, context, timestep):
    dtype, device = hidden.dtype, hidden.device
    table = model.scale_shift_table.to(device=device, dtype=dtype)
    mod = table[6:9][None, None] + timestep[:, :, 6:9, :]
    shift, scale, gate = mod.unbind(dim=2)
    query = F.rms_norm(hidden, (WIDTH,), eps=1e-6) * (1.0 + scale) + shift
    prompt = model.prompt_scale_shift_table.to(device=device, dtype=context.dtype)
    shift_kv, scale_kv = prompt.unbind(dim=0)
    context_mod = context * (1.0 + scale_kv[None, None]) + shift_kv[None, None]
    attended = dense_attention(
        model.attention.store, block, query, context_mod,
        model.attention.q_norm_weight, model.attention.k_norm_weight,
        model.attention.has_gate,
    )
    return hidden + attended * gate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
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
        raise ValueError("--block must be in [0,47]")
    if min(args.query_tokens, args.context_tokens, args.rank) <= 0 or not 2 <= args.steps <= 20:
        raise ValueError("positive token/rank values and 2..20 steps required")
    path = args.gguf or (DEFAULT_GGUF if DEFAULT_GGUF.is_file() else DOCUMENTED_GGUF)
    if not path.is_file():
        raise FileNotFoundError(str(path))
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device("cuda" if args.device == "cuda" or
                          (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    torch.manual_seed(args.seed)
    started = time.perf_counter()
    emit("opening_real_gguf", path=str(path), block=args.block, device=str(device))
    model = GGUFVideoTextCrossAttentionBlock(
        path, block=args.block, rank=args.rank, alpha=float(args.rank),
        compute_dtype=dtype,
    ).to(device)
    reference_store = model.attention.store
    video = torch.randn((1, args.query_tokens, WIDTH), device=device, dtype=dtype)
    context = torch.randn((1, args.context_tokens, WIDTH), device=device, dtype=dtype)
    timestep = torch.randn((1, 1, 9, WIDTH), device=device, dtype=dtype) * 0.01
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    reference = dense_block_reference(model, args.block, video, context, timestep)
    dense_seconds = time.perf_counter() - t0
    emit("dense_block_prefix_reference_complete", seconds=round(dense_seconds, 4), **memory(device))
    t0 = time.perf_counter()
    actual = model(video, context, timestep)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    forward_seconds = time.perf_counter() - t0
    max_abs = float((actual.float() - reference.float()).abs().max().item())
    torch.testing.assert_close(actual.float(), reference.float(), rtol=2e-3, atol=2e-3)
    emit("video_text_block_prefix_parity_passed", max_abs_error=max_abs,
         seconds=round(forward_seconds, 4), **memory(device))
    del actual, reference, video, context, timestep

    trainable = {f"{name}.{factor}": p
                 for name, layer in (("to_q", model.attention.to_q),
                                     ("to_k", model.attention.to_k),
                                     ("to_v", model.attention.to_v),
                                     ("to_out", model.attention.to_out),
                                     ("to_gate", model.attention.to_gate))
                 if layer is not None
                 for factor, p in (("A", layer.lora_A.weight), ("B", layer.lora_B.weight))}
    initial = {n: p.detach().clone() for n, p in trainable.items()}
    optimizer = torch.optim.Adam(list(trainable.values()), lr=1e-3)
    losses, durations, peak_ram, peak_vram = [], [], memory(device)["ram_rss_bytes"], 0
    emit("video_text_block_prefix_training_started", steps=args.steps,
         trainable_parameters=sum(p.numel() for p in trainable.values()))
    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        hidden = torch.randn((1, args.query_tokens, WIDTH), device=device, dtype=dtype, requires_grad=True)
        ctx = torch.randn((1, args.context_tokens, WIDTH), device=device, dtype=dtype, requires_grad=True)
        mod = torch.randn((1, 1, 9, WIDTH), device=device, dtype=dtype) * 0.01
        t0 = time.perf_counter()
        output = model(hidden, ctx, mod)
        loss = output.float().square().mean()
        if not torch.isfinite(loss):
            raise RuntimeError(f"non_finite_loss_step_{step}")
        loss.backward()
        if hidden.grad is None or not torch.isfinite(hidden.grad).all():
            raise RuntimeError(f"invalid_video_gradient_step_{step}")
        if ctx.grad is None or not torch.isfinite(ctx.grad).all():
            raise RuntimeError(f"invalid_context_gradient_step_{step}")
        if any(p.grad is None or not torch.isfinite(p.grad).all() for p in trainable.values()):
            raise RuntimeError(f"invalid_lora_gradient_step_{step}")
        optimizer.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        duration = time.perf_counter() - t0
        losses.append(float(loss.detach().item()))
        durations.append(round(duration, 4))
        stats = memory(device)
        peak_ram = max(peak_ram, stats["ram_rss_bytes"])
        peak_vram = max(peak_vram, stats.get("vram_peak_allocated_bytes", 0))
        emit("block_progress", block=args.block, step=step, total_steps=args.steps,
             loss=losses[-1], seconds=durations[-1], **stats)
        del hidden, ctx, mod, output, loss

    changes = {n: float((p.detach() - initial[n]).abs().max().item())
               for n, p in trainable.items()}
    unchanged = [n for n, v in changes.items() if v == 0.0]
    if unchanged:
        raise RuntimeError("lora_parameters_unchanged:" + ",".join(unchanged))
    model.close()
    del model, optimizer, trainable, initial, reference_store
    gc.collect()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    final_memory = memory(device)
    print(json.dumps({
        "status": "ok", "test": "real_sulphur_video_text_cross_attention_block_prefix",
        "gguf_path": str(path), "block": args.block,
        "query_tokens": args.query_tokens, "context_tokens": args.context_tokens,
        "stages": ["post_attention_rms_norm", "query_adaln", "prompt_kv_modulation",
                   "video_text_cross_attention", "timestep_gated_residual"],
        "gated_attention": True, "attention": "32_heads_x_128", "rope_applied": False,
        "device": str(device), "compute_dtype": str(dtype), "rank": args.rank,
        "optimizer_steps": args.steps, "dense_reference_seconds": round(dense_seconds, 4),
        "forward_seconds": round(forward_seconds, 4), "forward_max_abs_error": max_abs,
        "step_losses": losses, "step_seconds": durations, "max_lora_parameter_changes": changes,
        "peak_ram_rss_bytes": peak_ram, "peak_vram_allocated_bytes": peak_vram,
        "final_memory": final_memory, "elapsed_seconds": round(time.perf_counter() - started, 3),
    }, separators=(",", ":")))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(json.dumps({"status": "error",
                          "test": "real_sulphur_video_text_cross_attention_block_prefix",
                          "error_type": type(exc).__name__, "error": str(exc)[:240]},
                         separators=(",", ":")))
        raise SystemExit(1)
