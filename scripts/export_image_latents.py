"""Export one real LTX-2.3 image VAE latent for the still-image trainer.

Read TODO.md and dev_notes.md before changing implementation. This is a thin
bridge to the existing read-only lite_video inference checkout: it does not
copy or implement VAE code in the trainer repository.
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

DEFAULT_OUTPUT_DIR = ROOT / "cached_latents"


def resolve_inference_root(image_path: Path, explicit_root: Path | None) -> Path:
    """Find the actual lite_video checkout; never assume the model directory is the repo."""
    candidates: list[Path] = []
    if explicit_root is not None:
        candidates.append(explicit_root.expanduser().resolve())
    else:
        # The image commonly lives inside the inference checkout's dataset/frames
        # tree, so walk its parents first. This finds WAN_VIDEO for images under
        # WAN_VIDEO\frames\... without requiring another path argument.
        candidates.extend(image_path.parents)
        candidates.extend([
            Path(r"C:\Users\User\PycharmProjects\lite_video"),
            Path(r"C:\Users\User\PycharmProjects\WAN_VIDEO"),
            Path(r"C:\Users\User\PycharmProjects\pythonProject"),
        ])

    seen: set[str] = set()
    for candidate in candidates:
        candidate = candidate.resolve()
        key = os.path.normcase(str(candidate))
        if key in seen:
            continue
        seen.add(key)
        if (candidate / "engine" / "i2v_preprocess.py").is_file():
            return candidate

    checked = [str(p) for p in candidates]
    raise FileNotFoundError(
        "lite_video_checkout_not_found: expected engine\\i2v_preprocess.py; "
        f"checked={checked}. Pass --inference-root with the folder containing engine."
    )


def emit(stage: str, **fields) -> None:
    event = {
        "event": "block_progress",
        "stage": stage,
        "ram_rss_bytes": int(psutil.Process(os.getpid()).memory_info().rss),
        "vram_allocated_bytes": int(torch.cuda.memory_allocated()) if torch.cuda.is_available() else 0,
        "vram_reserved_bytes": int(torch.cuda.memory_reserved()) if torch.cuda.is_available() else 0,
        **fields,
    }
    print(json.dumps(event, separators=(",", ":")), file=sys.stderr, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True, help="Source still image.")
    parser.add_argument("--output", type=Path, default=None, help="Output .pt path; defaults to cached_latents/<image-stem>.pt.")
    parser.add_argument("--width", type=int, default=256, help="VAE input width; must be divisible by 32.")
    parser.add_argument("--height", type=int, default=256, help="VAE input height; must be divisible by 32.")
    parser.add_argument("--inference-root", type=Path, default=None,
                        help="Existing lite_video checkout (read-only). If omitted, locate it from the image path.")
    parser.add_argument("--vae", type=Path, default=None, help="Optional explicit Video VAE checkpoint.")
    args = parser.parse_args()

    image_path = args.image.expanduser().resolve()
    if not image_path.is_file():
        raise FileNotFoundError(f"image_not_found:{image_path}")
    inference_root = resolve_inference_root(image_path, args.inference_root)
    if args.width < 32 or args.height < 32 or args.width % 32 or args.height % 32:
        raise ValueError("width_and_height_must_be_positive_multiples_of_32")
    # Put this checkout first: another project may also expose a package named engine.
    sys.path.insert(0, str(inference_root))

    # Import the existing, tested preprocessing and VAE implementation. Do not
    # vendor VAE code or modify the inference checkout.
    from engine.i2v_preprocess import preprocess_reference_image
    from VAE.standalone_video_vae.runtime import StandaloneVideoVAE
    from management.settings import VIDEO_VAE

    vae_path = (args.vae or VIDEO_VAE).expanduser().resolve()
    if not vae_path.is_file():
        raise FileNotFoundError(f"video_vae_checkpoint_not_found:{vae_path}")
    output_path = (args.output or (DEFAULT_OUTPUT_DIR / f"{image_path.stem}.pt")).expanduser().resolve()
    if output_path.suffix.lower() != ".pt":
        raise ValueError("output_must_use_pt_extension")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    emit("image_preprocess_started", image=str(image_path), target_width=args.width,
         target_height=args.height)
    original_size, resized_size, crop_size, pixels = preprocess_reference_image(
        image_path, args.width, args.height
    )
    emit("image_preprocess_complete", original_size=list(original_size),
         resized_size=list(resized_size), crop_size=list(crop_size),
         pixel_shape=list(pixels.shape))

    vae = None
    try:
        emit("video_vae_load_started", checkpoint=str(vae_path))
        vae = StandaloneVideoVAE(str(vae_path), allow_tiled_fallback=True)
        emit("video_vae_encode_started")
        latent = vae.encode(pixels).detach().to(device="cpu", dtype=torch.float32).contiguous()
        expected = (1, 128, 1, args.height // 32, args.width // 32)
        if tuple(latent.shape) != expected:
            raise RuntimeError(f"encoded_latent_shape_mismatch:expected={expected}:actual={tuple(latent.shape)}")
        if latent.device.type != "cpu" or latent.dtype != torch.float32:
            raise RuntimeError("encoded_latent_must_be_cpu_fp32")
        if not bool(torch.isfinite(latent).all().item()):
            raise RuntimeError("encoded_latent_contains_non_finite_values")
        encoder_cpu = all(parameter.device.type == "cpu" for parameter in vae.model.encoder.parameters())
        if not encoder_cpu:
            raise RuntimeError("video_vae_encoder_not_offloaded_after_encode")
        emit("video_vae_encode_complete", latent_shape=list(latent.shape),
             latent_dtype=str(latent.dtype), latent_device=str(latent.device),
             encoder_cpu_after_encode=encoder_cpu)
    finally:
        if vae is not None:
            vae.close()
        del pixels

    torch.save(latent, output_path)
    # Verify the exact artifact that the trainer validation runner will load.
    saved = torch.load(output_path, map_location="cpu", weights_only=True)
    if not isinstance(saved, torch.Tensor) or tuple(saved.shape) != expected:
        raise RuntimeError("saved_latent_round_trip_validation_failed")
    if saved.dtype != torch.float32 or not bool(torch.isfinite(saved).all().item()):
        raise RuntimeError("saved_latent_round_trip_dtype_or_finiteness_failed")

    metadata = {
        "source_image": str(image_path),
        "video_vae_checkpoint": str(vae_path),
        "inference_root": str(inference_root),
        "original_image_size": list(original_size),
        "resized_cover_size": list(resized_size),
        "center_crop_size": list(crop_size),
        "latent_shape": list(saved.shape),
        "latent_dtype": str(saved.dtype),
        "latent_device": "cpu",
        "latent_format": "LTX-2.3 video VAE image latent [1,128,1,H/32,W/32]",
        "output_pt": str(output_path),
    }
    metadata_path = output_path.with_suffix(".json")
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    result = {
        "status": "ok",
        "test": "export_real_ltx23_image_vae_latent",
        "image": str(image_path),
        "vae_checkpoint": str(vae_path),
        "latent_path": str(output_path),
        "metadata_path": str(metadata_path),
        "latent_shape": list(saved.shape),
        "latent_dtype": str(saved.dtype),
        "latent_device": str(saved.device),
        "finite": bool(torch.isfinite(saved).all().item()),
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "ram_rss_bytes": int(psutil.Process(os.getpid()).memory_info().rss),
        "peak_vram_allocated_bytes": int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0,
    }
    print(json.dumps(result, separators=(",", ":")))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(json.dumps({
            "status": "error",
            "test": "export_real_ltx23_image_vae_latent",
            "error_type": type(error).__name__,
            "error": str(error)[:300],
        }, separators=(",", ":")))
        raise SystemExit(1)
