"""Real-GGUF video AdaLN timestep integration check.
Read TODO.md and dev_notes.md before changing this runner.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import psutil
import torch
import torch.nn.functional as F
from gguf import GGUFReader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_GGUF = ROOT / "models" / "diffusion_models" / "sulphur-2-distilled-Q4_K_M.gguf"
DOCUMENTED_GGUF = Path(r"C:\Users\User\PycharmProjects\pythonProject\models\diffusion_models\sulphur-2-distilled-Q4_K_M.gguf")

from trainer.adaln_timestep import compute_video_adaln, sinusoidal_timestep
from trainer.gguf import dequantize_gguf_array


def shape_of(tensor):
    return tuple(reversed([int(v) for v in tensor.shape]))


def reference_linear(tensors, prefix, layer, x, device, dtype):
    base = f"{prefix}.emb.timestep_embedder.{layer}" if layer.startswith("linear_") else f"{prefix}.{layer}"
    wt, bt = tensors[base + ".weight"], tensors[base + ".bias"]
    w = dequantize_gguf_array(wt.data, wt.tensor_type, shape_of(wt), torch.device("cpu"))
    b = dequantize_gguf_array(bt.data, bt.tensor_type, shape_of(bt), torch.device("cpu"))
    result = F.linear(x, w.to(device=device, dtype=dtype), b.to(device=device, dtype=dtype))
    del w, b
    return result


@torch.inference_mode()
def reference_outputs(gguf_path, sigma, device, dtype):
    with GGUFReader(str(gguf_path), "r") as reader:
        tensors = {str(t.name): t for t in reader.tensors}
        field = reader.fields.get("config")
        raw = field.contents()
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        config = json.loads(raw).get("transformer", {})
        scale = float(config.get("timestep_scale_multiplier", 1000.0))
        timestep = float(sigma) * scale

        x = sinusoidal_timestep(timestep, device=device, dtype=dtype)
        h = F.silu(reference_linear(tensors, "adaln_single", "linear_1", x, device, dtype))
        del x
        h = F.silu(reference_linear(tensors, "adaln_single", "linear_2", h, device, dtype))
        modulation = reference_linear(tensors, "adaln_single", "linear", h, device, dtype).reshape(1, 1, 9, 4096)
        del h

        x = sinusoidal_timestep(timestep, device=device, dtype=dtype)
        h = F.silu(reference_linear(tensors, "adaln_single", "linear_1", x, device, dtype))
        del x
        output = reference_linear(tensors, "adaln_single", "linear_2", h, device, dtype)[:, None, :]
        del h
    return modulation, output, scale, timestep


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gguf", type=Path, default=None)
    parser.add_argument("--sigma", type=float, default=0.5)
    args = parser.parse_args()
    gguf_path = args.gguf or (DEFAULT_GGUF if DEFAULT_GGUF.is_file() else DOCUMENTED_GGUF)
    if not gguf_path.is_file():
        raise FileNotFoundError(f"Sulphur GGUF not found: {gguf_path}")
    if not math.isfinite(args.sigma) or not 0.0 <= args.sigma <= 1.0:
        raise ValueError("sigma_must_be_between_zero_and_one")
    if not torch.cuda.is_available():
        raise RuntimeError("cuda_required")

    device, dtype = torch.device("cuda"), torch.float16
    torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    modulation, output, info = compute_video_adaln(
        gguf_path, args.sigma, device=device, compute_dtype=dtype
    )
    reference_mod, reference_out, ref_scale, ref_timestep = reference_outputs(
        gguf_path, args.sigma, device, dtype
    )
    torch.cuda.synchronize(device)
    mod_error = float((modulation - reference_mod).abs().max().item())
    out_error = float((output - reference_out).abs().max().item())
    if mod_error > 1e-3 or out_error > 1e-3:
        raise RuntimeError(f"adaln_reference_parity_failed:{mod_error}:{out_error}")
    if tuple(modulation.shape) != (1, 1, 9, 4096) or tuple(output.shape) != (1, 1, 4096):
        raise RuntimeError("adaln_output_shape_invalid")
    result = {
        "status": "ok", "test": "real_gguf_video_adaln_timestep",
        "gguf_path": str(gguf_path.resolve()), "sigma": args.sigma,
        "timestep": info["timestep"], "timestep_scale_multiplier": info["timestep_scale_multiplier"],
        "reference_timestep": ref_timestep, "reference_scale": ref_scale,
        "modulation_shape": list(modulation.shape), "output_embedding_shape": list(output.shape),
        "modulation_max_abs_error": mod_error, "output_embedding_max_abs_error": out_error,
        "finite": bool(torch.isfinite(modulation).all().item() and torch.isfinite(output).all().item()),
        "device": str(device), "compute_dtype": str(dtype),
        "peak_vram_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
        "vram_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
        "ram_rss_bytes": int(psutil.Process(os.getpid()).memory_info().rss),
        "elapsed_seconds": round(time.perf_counter() - started, 4),
        "scope": "real_gguf_video_adaln_single_modulation_and_output_embedding; not_yet_wired_into_training_step",
    }
    print(json.dumps(result, separators=(",", ":")))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(json.dumps({"status": "error", "test": "real_gguf_video_adaln_timestep",
                          "error_type": type(error).__name__, "error": str(error)[:220]},
                         separators=(",", ":")))
        raise SystemExit(1)
