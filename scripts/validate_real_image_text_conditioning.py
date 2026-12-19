"""Hardware integration check for real Gemma -> LTX-2.3 video text context.
Read TODO.md and dev_notes.md before changing this runner.
"""
from __future__ import annotations

import argparse
import hashlib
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

from inference.lite_video.management.settings import (
    CONNECTOR_PROJECTION, GEMMA_GGUF, GEMMA_N_GPU_LAYERS, LTX_GGUF,
)
from trainer.image_text_conditioning import encode_video_prompt_v23


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", required=True, help="Exact caption/prompt to encode.")
    parser.add_argument("--gemma", type=Path, default=GEMMA_GGUF)
    parser.add_argument("--projection", type=Path, default=CONNECTOR_PROJECTION)
    parser.add_argument("--gguf", type=Path, default=LTX_GGUF)
    parser.add_argument("--gpu-layers", type=int, default=GEMMA_N_GPU_LAYERS)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "cached_conditioning" / "text_context.pt")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("cuda_required")
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    process = psutil.Process(os.getpid())

    def progress(stage: str, **fields) -> None:
        torch.cuda.synchronize(device)
        event = {
            "event": "block_progress",
            "stage": stage,
            "ram_rss_bytes": int(process.memory_info().rss),
            "vram_allocated_bytes": int(torch.cuda.memory_allocated(device)),
            "vram_reserved_bytes": int(torch.cuda.memory_reserved(device)),
            **fields,
        }
        print(json.dumps(event, separators=(",", ":")), flush=True)

    context = encode_video_prompt_v23(
        args.prompt,
        gemma_path=args.gemma,
        projection_path=args.projection,
        gguf_path=args.gguf,
        gpu_layers=args.gpu_layers,
        progress_callback=progress,
    )
    if context.ndim != 3 or context.shape[0] != 1 or context.shape[-1] != 4096:
        raise RuntimeError(f"invalid_final_text_context_shape:{tuple(context.shape)}")
    if context.device.type != "cuda" or not bool(torch.isfinite(context).all().item()):
        raise RuntimeError("final_text_context_must_be_finite_cuda_tensor")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    cpu_context = context.detach().to(device="cpu", dtype=torch.float32).contiguous()
    torch.save({"text_context": cpu_context}, args.output)
    metadata_path = args.output.with_suffix(".json")
    metadata = {
        "test": "real_gemma_ltx23_video_text_conditioning",
        "prompt_sha256": hashlib.sha256(args.prompt.encode("utf-8")).hexdigest(),
        "context_path": str(args.output.resolve()),
        "context_shape": list(cpu_context.shape),
        "context_dtype": str(cpu_context.dtype),
        "context_device": str(cpu_context.device),
        "gemma_path": str(args.gemma.resolve()),
        "projection_path": str(args.projection.resolve()),
        "gguf_path": str(args.gguf.resolve()),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    torch.cuda.synchronize(device)
    result = {
        "status": "ok",
        "test": "real_gemma_ltx23_video_text_conditioning",
        **metadata,
        "conditioning_execution_device": "cuda",
        "finite": bool(torch.isfinite(cpu_context).all().item()),
        "peak_vram_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
        "peak_vram_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
        "ram_rss_bytes": int(process.memory_info().rss),
        "elapsed_seconds": round(time.perf_counter() - started, 4),
        "scope": "real_gemma_49_layer_capture_video_aggregate_projection_and_8_streamed_video_connector_blocks; no_audio_branch",
    }
    print(json.dumps(result, separators=(",", ":")))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(json.dumps({
            "status": "error",
            "test": "real_gemma_ltx23_video_text_conditioning",
            "error_type": type(error).__name__,
            "error": str(error)[:240],
        }, separators=(",", ":")))
        raise SystemExit(1)
