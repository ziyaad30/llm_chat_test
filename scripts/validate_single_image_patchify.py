"""Real-GGUF one-image latent packing and patchifier check. Read TODO.md/dev_notes.md first."""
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

from trainer.video_input import image_latent_to_video_tokens, image_position_bounds, project_video_tokens, validate_image_latent

DEFAULT_GGUF = ROOT / "models" / "diffusion_models" / "sulphur-2-distilled-Q4_K_M.gguf"
DOCUMENTED_GGUF = Path(r"C:\Users\User\PycharmProjects\pythonProject\models\diffusion_models\sulphur-2-distilled-Q4_K_M.gguf")


def emit(stage: str, device: torch.device, **fields) -> None:
    event = {"event": "block_progress", "stage": stage,
             "ram_rss_bytes": int(psutil.Process(os.getpid()).memory_info().rss), **fields}
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        event.update({
            "vram_allocated_bytes": int(torch.cuda.memory_allocated(device)),
            "vram_reserved_bytes": int(torch.cuda.memory_reserved(device)),
            "vram_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
            "vram_free_bytes": int(torch.cuda.mem_get_info(device)[0]),
        })
    print(json.dumps(event, separators=(",", ":")), file=sys.stderr, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gguf", type=Path, default=None)
    parser.add_argument("--latent", type=Path, default=None, help="Optional cached [1,128,1,H/32,W/32] CPU tensor")
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--fps", type=float, default=24.0)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    args = parser.parse_args()
    if args.height < 32 or args.width < 32 or args.height % 32 or args.width % 32:
        raise ValueError("height_and_width_must_be_positive_multiples_of_32")
    path = args.gguf or (DEFAULT_GGUF if DEFAULT_GGUF.is_file() else DOCUMENTED_GGUF)
    if not path.is_file():
        raise FileNotFoundError(path)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA_requested_but_unavailable")
    device = torch.device("cuda" if args.device == "cuda" or
                          (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    if args.latent:
        latent = torch.load(args.latent, map_location="cpu", weights_only=True)
        source_kind = "cached_tensor"
    else:
        # Synthetic values isolate latent layout and the real GGUF patchifier.
        latent = torch.randn((1, 128, 1, args.height // 32, args.width // 32), dtype=torch.float32)
        source_kind = "synthetic_latent"
    latent_h, latent_w = validate_image_latent(latent)
    if (latent_h, latent_w) != (args.height // 32, args.width // 32):
        raise ValueError("latent_geometry_does_not_match_requested_image_dimensions")
    emit("image_latent_validated", device, latent_shape=list(latent.shape), source=source_kind)
    tokens = image_latent_to_video_tokens(latent)
    bounds = image_position_bounds(latent, fps=args.fps, device=device)
    emit("image_latent_packed", device, token_shape=list(tokens.shape),
         position_bounds_shape=list(bounds.shape))
    projection, metadata = project_video_tokens(path, tokens, device=device, compute_dtype=dtype)
    emit("real_gguf_patchify_complete", device, output_shape=list(projection.shape),
         quantization=metadata["weight_quantization"])
    result = {
        "status": "ok",
        "test": "real_sulphur_single_image_latent_patchify",
        "gguf_path": str(path),
        "latent_source": source_kind,
        "latent_shape": list(latent.shape),
        "image_dimensions": [args.height, args.width],
        "latent_geometry": [latent_h, latent_w],
        "video_token_shape": list(tokens.shape),
        "position_bounds_shape": list(bounds.shape),
        "patchify": metadata,
        "projected_hidden_shape": list(projection.shape),
        "device": str(device),
        "compute_dtype": str(dtype),
        "finite": bool(torch.isfinite(projection).all().item()),
        "elapsed_seconds": round(time.perf_counter() - started, 4),
        "peak_vram_allocated_bytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0,
        "ram_rss_bytes": int(psutil.Process(os.getpid()).memory_info().rss),
        "scope": "real_gguf_patchify_and_single_image_token_geometry; VAE_encoding_and_diffusion_objective_not_tested",
    }
    print(json.dumps(result, separators=(",", ":")))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(json.dumps({"status": "error", "test": "real_sulphur_single_image_latent_patchify",
                          "error_type": type(error).__name__, "error": str(error)[:240]},
                         separators=(",", ":")))
        raise SystemExit(1)
