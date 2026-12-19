"""Real-GGUF composed video attention-prefix validation. Read TODO.md and dev_notes.md."""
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

from trainer.video_attention import (
    WIDTH, HEADS, HEAD_DIM, make_video_position_grid, make_split_rope,
    apply_split_rope,
)
from trainer.video_attention_block_prefix import GGUFVideoAttentionBlockPrefix

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GGUF = ROOT / "models" / "diffusion_models" / "sulphur-2-distilled-Q4_K_M.gguf"
DOCUMENTED_GGUF = Path(r"C:\Users\User\PycharmProjects\pythonProject\models\diffusion_models\sulphur-2-distilled-Q4_K_M.gguf")


def emit(stage, **values):
    print(json.dumps({"event": "progress", "stage": stage, **values},
                     separators=(",", ":")), file=sys.stderr, flush=True)


def memory(device):
    stats = {"ram_rss_bytes": int(psutil.Process(os.getpid()).memory_info().rss)}
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        stats.update({
            "vram_allocated_bytes": int(torch.cuda.memory_allocated(device)),
            "vram_reserved_bytes": int(torch.cuda.memory_reserved(device)),
            "vram_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
            "vram_free_bytes": int(torch.cuda.mem_get_info(device)[0]),
        })
    return stats


def dense_linear(store, name, x):
    source = store.tensor(name)
    weight = source.dequantize("cpu").to(device=x.device, dtype=x.dtype)
    bias = source.dequantize_bias("cpu")
    if bias is not None:
        bias = bias.to(device=x.device, dtype=x.dtype)
    del source
    return F.linear(x, weight, bias)


@torch.no_grad()
def dense_attention(store, prefix, x, context, q_norm, k_norm, *,
                    tokens, context_tokens, rope_bounds=None, norm_eps=1e-6):
    q = dense_linear(store, prefix + "to_q.weight", x)
    k = dense_linear(store, prefix + "to_k.weight", context)
    v = dense_linear(store, prefix + "to_v.weight", context)
    q = F.rms_norm(q, (WIDTH,), weight=q_norm.to(q.dtype), eps=norm_eps)
    k = F.rms_norm(k, (WIDTH,), weight=k_norm.to(k.dtype), eps=norm_eps)
    b = x.shape[0]
    q = q.view(b, tokens, HEADS, HEAD_DIM).transpose(1, 2)
    k = k.view(b, context_tokens, HEADS, HEAD_DIM).transpose(1, 2)
    v = v.view(b, context_tokens, HEADS, HEAD_DIM).transpose(1, 2)
    if rope_bounds is not None:
        freqs = make_split_rope(rope_bounds, dtype=q.dtype)
        q, k = apply_split_rope(q, freqs), apply_split_rope(k, freqs)
    y = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
    y = y.transpose(1, 2).contiguous().view(b, tokens, WIDTH)
    gate_name = prefix + "to_gate_logits.weight"
    if any(str(t.name) == gate_name for t in store.reader.tensors):
        gate = dense_linear(store, gate_name, x).view(b, tokens, HEADS)
        y = (y.view(b, tokens, HEADS, HEAD_DIM) *
             (2.0 * torch.sigmoid(gate).unsqueeze(-1))).reshape(b, tokens, WIDTH)
    return dense_linear(store, prefix + "to_out.0.weight", y)


@torch.no_grad()
def dense_prefix(model, video, context, timestep, bounds):
    device, dtype = video.device, video.dtype
    sa_store = model.self_attention.store
    ca_store = model.text_attention.attention.store
    table = model.scale_shift_table.to(device=device, dtype=dtype)
    mod = table[:3][None, None] + timestep[:, :, :3, :]
    shift, scale, gate = mod.unbind(dim=2)
    sa_input = F.rms_norm(video, (WIDTH,), eps=1e-6) * (1.0 + scale) + shift
    sa = dense_attention(
        sa_store, f"transformer_blocks.{model.block}.attn1.", sa_input, sa_input,
        model.self_attention.q_norm_weight, model.self_attention.k_norm_weight,
        tokens=video.shape[1], context_tokens=video.shape[1],
        rope_bounds=bounds, norm_eps=1e-5,
    )
    hidden = video + sa * gate

    ca_table = model.text_attention.scale_shift_table.to(device=device, dtype=dtype)
    ca_mod = ca_table[6:9][None, None] + timestep[:, :, 6:9, :]
    shift_q, scale_q, residual_gate = ca_mod.unbind(dim=2)
    q_input = F.rms_norm(hidden, (WIDTH,), eps=1e-6) * (1.0 + scale_q) + shift_q
    prompt = model.text_attention.prompt_scale_shift_table.to(device=device, dtype=dtype)
    shift_kv, scale_kv = prompt.unbind(dim=0)
    context_mod = context * (1.0 + scale_kv[None, None]) + shift_kv[None, None]
    ca = dense_attention(
        ca_store, f"transformer_blocks.{model.block}.attn2.", q_input, context_mod,
        model.text_attention.attention.q_norm_weight,
        model.text_attention.attention.k_norm_weight,
        tokens=video.shape[1], context_tokens=context.shape[1], norm_eps=1e-6,
    )
    return hidden + ca * residual_gate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gguf", type=Path, default=None)
    p.add_argument("--block", type=int, default=0)
    p.add_argument("--frames", type=int, default=2)
    p.add_argument("--latent-height", type=int, default=2)
    p.add_argument("--latent-width", type=int, default=2)
    p.add_argument("--context-tokens", type=int, default=1024)
    p.add_argument("--fps", type=float, default=24.0)
    p.add_argument("--rank", type=int, default=2)
    p.add_argument("--steps", type=int, default=3)
    p.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    p.add_argument("--seed", type=int, default=1234)
    a = p.parse_args()
    tokens = a.frames * a.latent_height * a.latent_width
    if not 0 <= a.block < 48 or min(a.frames, a.latent_height, a.latent_width,
                                    a.context_tokens, a.rank) <= 0 or not 2 <= a.steps <= 20:
        raise ValueError("invalid_block_geometry_context_rank_or_steps")
    path = a.gguf or (DEFAULT_GGUF if DEFAULT_GGUF.is_file() else DOCUMENTED_GGUF)
    if not path.is_file():
        raise FileNotFoundError(str(path))
    if a.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device("cuda" if a.device == "cuda" or
                          (a.device == "auto" and torch.cuda.is_available()) else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    torch.manual_seed(a.seed)
    started = time.perf_counter()
    emit("opening_real_gguf", path=str(path), block=a.block, device=str(device))
    model = GGUFVideoAttentionBlockPrefix(
        path, block=a.block, rank=a.rank, alpha=float(a.rank), compute_dtype=dtype
    ).to(device)
    bounds = make_video_position_grid(
        a.frames, a.latent_height, a.latent_width, fps=a.fps, device=device
    )
    video = torch.randn((1, tokens, WIDTH), device=device, dtype=dtype)
    context = torch.randn((1, a.context_tokens, WIDTH), device=device, dtype=dtype)
    timestep = torch.randn((1, tokens, 9, WIDTH), device=device, dtype=dtype) * 0.01
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    expected = dense_prefix(model, video, context, timestep, bounds)
    dense_seconds = time.perf_counter() - t0
    emit("dense_composed_prefix_reference_complete", seconds=round(dense_seconds, 4),
         **memory(device))
    t0 = time.perf_counter()
    actual = model(video, context, timestep, bounds)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    forward_seconds = time.perf_counter() - t0
    error = float((actual.float() - expected.float()).abs().max().item())
    torch.testing.assert_close(actual.float(), expected.float(), rtol=3e-3, atol=3e-3)
    if not torch.isfinite(actual).all():
        raise RuntimeError("non_finite_composed_prefix_output")
    emit("composed_video_attention_prefix_parity_passed",
         max_abs_error=error, seconds=round(forward_seconds, 4), **memory(device))
    del actual, expected, video, context, timestep

    trainable = {f"{name}.{factor}": param
                 for name, layer in (
                     ("sa_q", model.self_attention.to_q),
                     ("sa_k", model.self_attention.to_k),
                     ("sa_v", model.self_attention.to_v),
                     ("sa_out", model.self_attention.to_out),
                     ("sa_gate", model.self_attention.to_gate),
                     ("ca_q", model.text_attention.attention.to_q),
                     ("ca_k", model.text_attention.attention.to_k),
                     ("ca_v", model.text_attention.attention.to_v),
                     ("ca_out", model.text_attention.attention.to_out),
                     ("ca_gate", model.text_attention.attention.to_gate),
                 ) if layer is not None
                 for factor, param in (("A", layer.lora_A.weight), ("B", layer.lora_B.weight))}
    initial = {name: param.detach().clone() for name, param in trainable.items()}
    optimizer = torch.optim.Adam(list(trainable.values()), lr=1e-3)
    losses, durations = [], []
    peak_ram = memory(device)["ram_rss_bytes"]
    peak_vram = 0
    emit("composed_video_prefix_training_started", steps=a.steps,
         trainable_parameters=sum(param.numel() for param in trainable.values()))
    for step in range(1, a.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        hidden = torch.randn((1, tokens, WIDTH), device=device, dtype=dtype, requires_grad=True)
        ctx = torch.randn((1, a.context_tokens, WIDTH), device=device, dtype=dtype, requires_grad=True)
        mod = torch.randn((1, tokens, 9, WIDTH), device=device, dtype=dtype) * 0.01
        t0 = time.perf_counter()
        output = model(hidden, ctx, mod, bounds)
        loss = output.float().square().mean()
        if not torch.isfinite(loss):
            raise RuntimeError(f"non_finite_loss_step_{step}")
        loss.backward()
        if hidden.grad is None or not torch.isfinite(hidden.grad).all():
            raise RuntimeError(f"invalid_video_gradient_step_{step}")
        if ctx.grad is None or not torch.isfinite(ctx.grad).all():
            raise RuntimeError(f"invalid_context_gradient_step_{step}")
        if any(param.grad is None or not torch.isfinite(param.grad).all()
               for param in trainable.values()):
            raise RuntimeError(f"invalid_lora_gradient_step_{step}")
        optimizer.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        seconds = time.perf_counter() - t0
        losses.append(float(loss.detach().item()))
        durations.append(round(seconds, 4))
        stats = memory(device)
        peak_ram = max(peak_ram, stats["ram_rss_bytes"])
        peak_vram = max(peak_vram, stats.get("vram_peak_allocated_bytes", 0))
        emit("block_progress", block=a.block, step=step, total_steps=a.steps,
             loss=losses[-1], seconds=durations[-1], **stats)
        del hidden, ctx, mod, output, loss

    changes = {name: float((param.detach() - initial[name]).abs().max().item())
               for name, param in trainable.items()}
    unchanged = [name for name, value in changes.items() if value == 0.0]
    if unchanged:
        raise RuntimeError("lora_parameters_unchanged:" + ",".join(unchanged))
    model.close()
    del model, optimizer, trainable, initial, bounds
    gc.collect()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    print(json.dumps({
        "status": "ok", "test": "real_sulphur_video_self_and_text_attention_prefix",
        "gguf_path": str(path), "block": a.block,
        "position_geometry": [a.frames, a.latent_height, a.latent_width],
        "video_tokens": tokens, "context_tokens": a.context_tokens,
        "stages": ["self_attention_adaln_rope_gated_residual",
                   "text_cross_attention_query_adaln_prompt_kv_modulation_gated_residual"],
        "audio_training": False, "ffn_included": False,
        "device": str(device), "compute_dtype": str(dtype), "rank": a.rank,
        "optimizer_steps": a.steps, "dense_reference_seconds": round(dense_seconds, 4),
        "forward_seconds": round(forward_seconds, 4), "forward_max_abs_error": error,
        "step_losses": losses, "step_seconds": durations,
        "max_lora_parameter_changes": changes, "peak_ram_rss_bytes": peak_ram,
        "peak_vram_allocated_bytes": peak_vram, "final_memory": memory(device),
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }, separators=(",", ":")))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(json.dumps({"status": "error",
                          "test": "real_sulphur_video_self_and_text_attention_prefix",
                          "error_type": type(exc).__name__, "error": str(exc)[:240]},
                         separators=(",", ":")))
        raise SystemExit(1)
