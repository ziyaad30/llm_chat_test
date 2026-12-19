"""Preprocess the existing feet_dataset manifest into image-latent and text-context caches.

Read TODO.md and dev_notes.md before changing this script. Each artifact is
created in a separate child process so VAE/Gemma native memory is returned to
Windows before the next stage or dataset sample starts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from inference.lite_video.management.settings import (
    CONNECTOR_PROJECTION,
    GEMMA_GGUF,
    GEMMA_N_GPU_LAYERS,
    LTX_GGUF,
    VIDEO_VAE,
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
CACHE_VERSION = 1


def emit(stage: str, **fields) -> None:
    print(json.dumps({"event": "block_progress", "stage": stage, **fields},
                     separators=(",", ":")), flush=True)


def file_fingerprint(path: Path) -> dict:
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"model_asset_not_found:{path}")
    stat = path.stat()
    return {
        "path": str(path),
        "size_bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }


def cache_key(relative_image: str) -> str:
    path = Path(relative_image)
    digest = hashlib.sha1(relative_image.replace("\\", "/").encode("utf-8")).hexdigest()[:8]
    return f"{path.stem}__{digest}"


def load_dataset(dataset_root: Path) -> list[dict]:
    root = dataset_root.expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"dataset_root_not_found:{root}")

    manifest = root / "dataset.json"
    images_dir = root / "images"
    captions_dir = root / "captions"
    validated = []

    # Modal's canonical dataset format: dataset.json plus images/ and captions/.
    if manifest.is_file():
        if not images_dir.is_dir() or not captions_dir.is_dir():
            raise FileNotFoundError(
                "manifest_dataset_must_contain_images_and_captions_directories"
            )
        records = json.loads(manifest.read_text(encoding="utf-8-sig"))
        if not isinstance(records, list) or not records:
            raise ValueError("dataset_json_must_be_a_non_empty_array")
        seen = set()
        for index, record in enumerate(records):
            if not isinstance(record, dict):
                raise ValueError(f"dataset_record_{index}_must_be_an_object")
            relative = record.get("video")
            caption = record.get("caption")
            if not isinstance(relative, str) or not relative.strip():
                raise ValueError(f"dataset_record_{index}_missing_video_path")
            if not isinstance(caption, str) or not caption.strip():
                raise ValueError(f"dataset_record_{index}_missing_caption")
            relative_path = Path(relative)
            if relative_path.is_absolute() or ".." in relative_path.parts:
                raise ValueError(f"dataset_record_{index}_video_path_must_be_relative")
            image = (root / relative_path).resolve()
            try:
                image.relative_to(images_dir.resolve())
            except ValueError as exc:
                raise ValueError(
                    f"dataset_record_{index}_image_must_resolve_under_images"
                ) from exc
            if image.suffix.lower() not in IMAGE_EXTENSIONS or not image.is_file():
                raise FileNotFoundError(f"dataset_image_missing_or_unsupported:{image}")
            normalized = relative.replace("\\", "/")
            if normalized in seen:
                raise ValueError(f"duplicate_dataset_image:{normalized}")
            seen.add(normalized)
            validated.append({
                "index": index,
                "relative_image": normalized,
                "image": image,
                "caption": caption.strip(),
            })
        return validated

    # Local captioned_feet staging format: flat image + same-stem .txt pairs.
    image_files = sorted(
        path for path in root.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not image_files:
        raise FileNotFoundError(
            f"no_dataset_json_or_flat_image_files_found:{root}"
        )
    for index, image in enumerate(image_files):
        caption_path = image.with_suffix(".txt")
        if not caption_path.is_file():
            raise FileNotFoundError(f"matching_caption_file_not_found:{caption_path}")
        caption = caption_path.read_text(encoding="utf-8-sig").strip()
        if not caption:
            raise ValueError(f"empty_caption_file:{caption_path}")
        validated.append({
            "index": index,
            "relative_image": image.name,
            "image": image.resolve(),
            "caption": caption,
            "caption_file": str(caption_path.resolve()),
        })
    return validated

def metadata_matches(
    metadata_path: Path,
    latent_path: Path,
    context_path: Path,
    image: Path,
    caption_hash: str,
    image_fingerprint: dict,
    model_fingerprints: dict,
    width: int,
    height: int,
) -> bool:
    if (not latent_path.is_file() or not latent_path.with_suffix(".json").is_file()
            or not context_path.is_file() or not metadata_path.is_file()):
        return False
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        return (
            metadata.get("cache_version") == CACHE_VERSION
            and metadata.get("source_image") == str(image.resolve())
            and metadata.get("image_fingerprint") == image_fingerprint
            and metadata.get("caption_sha256") == caption_hash
            and metadata.get("model_fingerprints") == model_fingerprints
            and metadata.get("width") == width
            and metadata.get("height") == height
        )
    except (OSError, ValueError, TypeError):
        return False


def run_child(command: list[str], sample_index: int, stage: str) -> None:
    emit("child_process_started", sample=sample_index, child_stage=stage)
    completed = subprocess.run(command, cwd=ROOT, check=False)
    if completed.returncode != 0:
        raise RuntimeError(
            f"sample_{sample_index}_{stage}_failed_with_exit_code_{completed.returncode}"
        )
    emit("child_process_complete", sample=sample_index, child_stage=stage)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True,
                        help="Modal feet_dataset (dataset.json/images/captions) or flat image/.txt pairs such as captioned_feet.")
    parser.add_argument("--latents-dir", type=Path, default=ROOT / "cached_latents")
    parser.add_argument("--conditioning-dir", type=Path, default=ROOT / "cached_conditioning")
    parser.add_argument("--width", type=int, default=768)
    parser.add_argument("--height", type=int, default=768)
    parser.add_argument("--vae", type=Path, default=VIDEO_VAE)
    parser.add_argument("--gemma", type=Path, default=GEMMA_GGUF)
    parser.add_argument("--projection", type=Path, default=CONNECTOR_PROJECTION)
    parser.add_argument("--gguf", type=Path, default=LTX_GGUF)
    parser.add_argument("--gpu-layers", type=int, default=GEMMA_N_GPU_LAYERS)
    parser.add_argument("--limit", type=int, default=0,
                        help="Optional maximum number of manifest records to preprocess; 0 means all.")
    parser.add_argument("--force", action="store_true",
                        help="Rebuild cache entries even when their metadata is current.")
    args = parser.parse_args()

    if args.width < 32 or args.height < 32 or args.width % 32 or args.height % 32:
        raise ValueError("width_and_height_must_be_positive_multiples_of_32")
    records = load_dataset(args.dataset_root)
    if args.limit < 0:
        raise ValueError("limit_must_be_non_negative")
    if args.limit:
        records = records[:args.limit]

    latents_dir = args.latents_dir.expanduser().resolve()
    conditioning_dir = args.conditioning_dir.expanduser().resolve()
    latents_dir.mkdir(parents=True, exist_ok=True)
    conditioning_dir.mkdir(parents=True, exist_ok=True)

    model_fingerprints = {
        "video_vae": file_fingerprint(args.vae),
        "gemma": file_fingerprint(args.gemma),
        "projection": file_fingerprint(args.projection),
        "sulphur_gguf": file_fingerprint(args.gguf),
    }
    started = time.perf_counter()
    processed = skipped = 0
    for sample in records:
        index = sample["index"]
        image = sample["image"]
        caption = sample["caption"]
        key = cache_key(sample["relative_image"])
        latent_path = latents_dir / f"{key}.pt"
        context_path = conditioning_dir / f"{key}.pt"
        metadata_path = conditioning_dir / f"{key}.json"
        image_stat = image.stat()
        image_fingerprint = {
            "size_bytes": image_stat.st_size,
            "mtime_ns": image_stat.st_mtime_ns,
        }
        caption_hash = hashlib.sha256(caption.encode("utf-8")).hexdigest()

        if not args.force and metadata_matches(
            metadata_path, latent_path, context_path, image, caption_hash,
            image_fingerprint, model_fingerprints, args.width, args.height,
        ):
            skipped += 1
            emit("dataset_sample_skipped_cache_current", sample=index,
                 image=sample["relative_image"], total=len(records), latent=str(latent_path),
                 conditioning=str(context_path), skipped=skipped)
            continue

        emit("dataset_sample_started", sample=index, total=len(records),
             image=sample["relative_image"], caption_sha256=caption_hash)
        latent_command = [
            sys.executable, str(ROOT / "scripts" / "export_image_latents.py"),
            "--image", str(image), "--output", str(latent_path),
            "--width", str(args.width), "--height", str(args.height),
            "--vae", str(args.vae.expanduser().resolve()),
        ]
        run_child(latent_command, index, "image_vae_latent")

        conditioning_command = [
            sys.executable, str(ROOT / "scripts" / "validate_real_image_text_conditioning.py"),
            "--prompt", caption, "--output", str(context_path),
            "--gemma", str(args.gemma.expanduser().resolve()),
            "--projection", str(args.projection.expanduser().resolve()),
            "--gguf", str(args.gguf.expanduser().resolve()),
            "--gpu-layers", str(args.gpu_layers),
        ]
        run_child(conditioning_command, index, "gemma_video_conditioning")

        latent_metadata_path = latent_path.with_suffix(".json")
        latent_metadata = json.loads(latent_metadata_path.read_text(encoding="utf-8"))
        latent_metadata.update({
            "dataset_relative_image": sample["relative_image"],
            "dataset_record_index": index,
        })
        latent_metadata_path.write_text(json.dumps(latent_metadata, indent=2), encoding="utf-8")

        conditioning_metadata_path = context_path.with_suffix(".json")
        conditioning_metadata = json.loads(conditioning_metadata_path.read_text(encoding="utf-8"))
        conditioning_metadata.update({
            "cache_version": CACHE_VERSION,
            "dataset_relative_image": sample["relative_image"],
            "dataset_record_index": index,
            "source_image": str(image.resolve()),
            "image_fingerprint": image_fingerprint,
            "caption": caption,
            "caption_sha256": caption_hash,
            "model_fingerprints": model_fingerprints,
            "width": args.width,
            "height": args.height,
            "latent_path": str(latent_path),
            "conditioning_path": str(context_path),
        })
        conditioning_metadata_path.write_text(
            json.dumps(conditioning_metadata, indent=2), encoding="utf-8"
        )
        processed += 1
        emit("dataset_sample_complete", sample=index, image=sample["relative_image"],
             latent=str(latent_path), conditioning=str(context_path), total=len(records),
             processed=processed, skipped=skipped)

    result = {
        "status": "ok",
        "test": "preprocess_still_image_training_dataset",
        "dataset_root": str(args.dataset_root.expanduser().resolve()),
        "manifest": str((args.dataset_root.expanduser().resolve() / "dataset.json")) if (args.dataset_root.expanduser().resolve() / "dataset.json").is_file() else None,
        "dataset_format": "modal_manifest" if (args.dataset_root.expanduser().resolve() / "dataset.json").is_file() else "flat_image_caption_pairs",
        "records_selected": len(records),
        "processed": processed,
        "skipped_current_cache": skipped,
        "latent_cache_dir": str(latents_dir),
        "conditioning_cache_dir": str(conditioning_dir),
        "width": args.width,
        "height": args.height,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "memory_strategy": "one_child_process_per_artifact_stage; sequential_samples; OS_reclaims_Gemma_and_VAE_process_memory",
        "scope": "dataset_manifest_image_latents_and_real_gemma_video_text_context; no_training",
    }
    print(json.dumps(result, separators=(",", ":")))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(json.dumps({
            "status": "error",
            "test": "preprocess_still_image_training_dataset",
            "error_type": type(error).__name__,
            "error": str(error)[:300],
        }, separators=(",", ":")))
        raise SystemExit(1)
