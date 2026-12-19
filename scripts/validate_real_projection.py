from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import psutil
import torch

from trainer.gguf import GGUFLinearStore


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GGUF = ROOT / "models" / "diffusion_models" / "sulphur-2-distilled-Q4_K_M.gguf"
DOCUMENTED_GGUF = Path(
    r"C:\Users\User\PycharmProjects\pythonProject\models\diffusion_models\sulphur-2-distilled-Q4_K_M.gguf"
)
TARGET = "transformer_blocks.0.attn1.to_q.weight"


def emit(stage: str, **values) -> None:
    print(json.dumps({"event": "progress", "stage": stage, **values},
                     separators=(",", ":")), flush=True)


def memory(device: torch.device) -> dict:
    process = psutil.Process(os.getpid())
    result = {"ram_rss_bytes": int(process.memory_info().rss)}
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        result.update({
            "vram_allocated_bytes": int(torch.cuda.memory_allocated(device)),
            "vram_reserved_bytes": int(torch.cuda.memory_reserved(device)),
            "vram_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
        })
    return result


def scalar_loss(layer, x, probe) -> torch.Tensor:
    return (layer(x) * probe).sum()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Real Sulphur GGUF projection parity and LoRA gradient validation."
    )
    parser.add_argument("--gguf", type=Path, default=None)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

    path = args.gguf or (
        DEFAULT_GGUF if DEFAULT_GGUF.is_file() else DOCUMENTED_GGUF
    )
    if not path.is_file():
        raise FileNotFoundError(f"Sulphur GGUF not found: {path}")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")
    device = torch.device(
        "cuda" if args.device == "cuda" or
        (args.device == "auto" and torch.cuda.is_available()) else "cpu"
    )
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    started = time.perf_counter()
    emit("opening_gguf", path=str(path), device=str(device))
    with GGUFLinearStore(path) as store:
        source = store.tensor(TARGET)
        emit("projection_metadata", tensor=TARGET, shape=list(source.shape),
             quantization=source.quantization, elements=source.n_elements)

        t0 = time.perf_counter()
        reference_weight = source.dequantize("cpu")
        reference_bias = source.dequantize_bias("cpu")
        if reference_bias is None:
            raise RuntimeError("Expected a matching GGUF projection bias.")
        dequant_seconds = time.perf_counter() - t0
        emit("weight_bias_dequantized", seconds=round(dequant_seconds, 4),
             **memory(device))

        layer = source.lora_layer(
            rank=2, alpha=2.0, compute_dtype=torch.float32
        ).to(device)
        in_features = source.shape[1]
        x = torch.randn((1, in_features), device=device,
                        dtype=torch.float32, requires_grad=True)

        # B is zero-initialized, so the initial LoRA-wrapped result must equal
        # the actual GGUF dense projection, including its bias.
        t0 = time.perf_counter()
        actual = layer(x)
        expected = torch.nn.functional.linear(
            x, reference_weight.to(device), reference_bias.to(device)
        )
        parity_max_abs = float((actual - expected).abs().max().item())
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
        parity_seconds = time.perf_counter() - t0
        emit("forward_parity_passed", max_abs_error=parity_max_abs,
             seconds=round(parity_seconds, 4), **memory(device))
        del actual, expected

        # Use non-zero factors so both A and B have meaningful derivatives.
        with torch.no_grad():
            layer.lora_A.weight.normal_(mean=0.0, std=0.01)
            layer.lora_B.weight.normal_(mean=0.0, std=0.01)
        probe = torch.randn((1, source.shape[0]), device=device,
                           dtype=torch.float32)
        t0 = time.perf_counter()
        loss = scalar_loss(layer, x, probe)
        loss.backward()
        backward_seconds = time.perf_counter() - t0
        if x.grad is None:
            raise RuntimeError("Input gradient was not produced.")
        for name, parameter in (
            ("lora_A", layer.lora_A.weight),
            ("lora_B", layer.lora_B.weight),
        ):
            if parameter.grad is None or not torch.isfinite(parameter.grad).all():
                raise RuntimeError(f"{name} gradient is missing or non-finite.")
        if not torch.isfinite(x.grad).all():
            raise RuntimeError("Input gradient is non-finite.")
        emit("backward_passed", loss=float(loss.detach().item()),
             seconds=round(backward_seconds, 4), **memory(device))

        # Central finite differences for one element in each trainable factor.
        # A random linear probe avoids the near-zero derivative cancellation
        # that can occur with a squared loss around a small LoRA update.
        epsilon = 1e-3
        finite_difference = {}
        for name, parameter in (
            ("lora_A", layer.lora_A.weight),
            ("lora_B", layer.lora_B.weight),
        ):
            index = (0, 0)
            analytic = float(parameter.grad[index].item())
            with torch.no_grad():
                original = float(parameter[index].item())
                parameter[index] = original + epsilon
                plus = float(scalar_loss(layer, x.detach(), probe).item())
                parameter[index] = original - epsilon
                minus = float(scalar_loss(layer, x.detach(), probe).item())
                parameter[index] = original
            numeric = (plus - minus) / (2.0 * epsilon)
            relative_error = abs(analytic - numeric) / max(
                1e-6, abs(analytic), abs(numeric)
            )
            finite_difference[name] = {
                "analytic": analytic,
                "numeric": numeric,
                "relative_error": relative_error,
            }
            if relative_error > 0.03:
                raise RuntimeError(
                    f"{name} finite-difference mismatch: "
                    f"analytic={analytic:.7g}, numeric={numeric:.7g}, "
                    f"relative_error={relative_error:.5g}"
                )
        emit("lora_finite_difference_passed", results=finite_difference,
             **memory(device))

        result = {
            "status": "ok",
            "test": "real_sulphur_gguf_projection_lora",
            "tensor": TARGET,
            "quantization": source.quantization,
            "shape": list(source.shape),
            "device": str(device),
            "forward_max_abs_error": parity_max_abs,
            "finite_difference": finite_difference,
            "dequant_seconds": round(dequant_seconds, 4),
            "forward_seconds": round(parity_seconds, 4),
            "backward_seconds": round(backward_seconds, 4),
            "elapsed_seconds": round(time.perf_counter() - started, 4),
            **memory(device),
        }
        print(json.dumps(result, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        emit("failed", error_type=type(exc).__name__, error=str(exc)[:240])
        raise SystemExit(1)
