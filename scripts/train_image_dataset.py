"""Train the cached still-image dataset with streamed Sulphur 2 video LoRA.
Read TODO.md and dev_notes.md before changing this script.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import random
import shutil
import sys
import time
from collections import deque
from pathlib import Path

import psutil
import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from inference.lite_video.management.settings import (
    CONNECTOR_PROJECTION, GEMMA_GGUF, LTX_GGUF, VIDEO_VAE,
)
from scripts.preprocess_image_dataset import (
    cache_key, file_fingerprint, load_dataset, metadata_matches,
)
from trainer.image_training_step import run_still_image_training_step
from trainer.video_output_head import GGUFVideoOutputHead
from trainer.video_streaming import StreamingVideoLoRABank


def load_tensor(path: Path, key: str | None = None) -> torch.Tensor:
    value = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(value, dict):
        if key is not None and key in value:
            value = value[key]
        elif len(value) == 1:
            value = next(iter(value.values()))
        else:
            raise ValueError(f"tensor_file_requires_key:{key}:{path.name}")
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"file_does_not_contain_tensor:{path}")
    return value


def resolve_gguf(explicit: Path | None) -> Path:
    documented = Path(r"C:\Users\User\PycharmProjects\pythonProject\models\diffusion_models\sulphur-2-distilled-Q4_K_M.gguf")
    candidate = explicit or (ROOT / "models" / "diffusion_models" / "sulphur-2-distilled-Q4_K_M.gguf")
    if not candidate.is_file() and explicit is None:
        candidate = documented
    if not candidate.is_file():
        raise FileNotFoundError(f"sulphur_gguf_not_found:{candidate}")
    return candidate.resolve()


def load_cached_records(args, gguf_path: Path) -> list[dict]:
    records = load_dataset(args.dataset_root)
    if args.limit:
        records = records[:args.limit]
    model_fingerprints = {
        "video_vae": file_fingerprint(args.vae),
        "gemma": file_fingerprint(args.gemma),
        "projection": file_fingerprint(args.projection),
        "sulphur_gguf": file_fingerprint(gguf_path),
    }
    latent_dir = args.latents_dir.resolve()
    context_dir = args.conditioning_dir.resolve()
    expected_latent_shape = [1, 128, 1, args.height // 32, args.width // 32]
    ready = []
    for record in records:
        key = cache_key(record["relative_image"])
        latent_path = latent_dir / f"{key}.pt"
        context_path = context_dir / f"{key}.pt"
        metadata_path = context_dir / f"{key}.json"
        stat = record["image"].stat()
        image_fingerprint = {"size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}
        import hashlib
        caption_hash = hashlib.sha256(record["caption"].encode("utf-8")).hexdigest()
        if not metadata_matches(
            metadata_path, latent_path, context_path, record["image"], caption_hash,
            image_fingerprint, model_fingerprints, args.width, args.height,
        ):
            raise RuntimeError(f"stale_or_missing_cache_pair:{record['relative_image']}")
        latent = load_tensor(latent_path)
        context = load_tensor(context_path, "text_context")
        if list(latent.shape) != expected_latent_shape:
            raise ValueError(f"latent_shape_mismatch:{record['relative_image']}:{list(latent.shape)}")
        if latent.device.type != "cpu" or latent.dtype != torch.float32 or not bool(torch.isfinite(latent).all()):
            raise ValueError(f"latent_must_be_finite_cpu_fp32:{record['relative_image']}")
        if context.ndim != 3 or context.shape[0] != 1 or context.shape[-1] != 4096:
            raise ValueError(f"text_context_shape_invalid:{record['relative_image']}:{list(context.shape)}")
        if context.device.type != "cpu" or context.dtype != torch.float32 or not bool(torch.isfinite(context).all()):
            raise ValueError(f"text_context_must_be_finite_cpu_fp32:{record['relative_image']}")
        ready.append({
            "image": record["relative_image"],
            "latent": latent.contiguous(),
            "context": context.contiguous(),
        })
        print(json.dumps({
            "event": "cache_pair_validated", "sample": len(ready),
            "total": len(records), "image": record["relative_image"],
            "latent_shape": expected_latent_shape,
            "context_shape": list(context.shape),
        }, separators=(",", ":")), flush=True)
    if not ready:
        raise RuntimeError("no_training_records_selected")
    return ready


def export_lora_safetensors(path: Path, *, bank, rank: int, alpha: float) -> int:
    """Export video-only LoRA factors in the exact reusable Sulphur runtime key format."""
    mappings = (
        ("attention_prefix.self_attention.to_q", "attn1.to_q"),
        ("attention_prefix.self_attention.to_k", "attn1.to_k"),
        ("attention_prefix.self_attention.to_v", "attn1.to_v"),
        ("attention_prefix.self_attention.to_out", "attn1.to_out.0"),
        ("attention_prefix.self_attention.to_gate", "attn1.to_gate_logits"),
        ("attention_prefix.text_attention.attention.to_q", "attn2.to_q"),
        ("attention_prefix.text_attention.attention.to_k", "attn2.to_k"),
        ("attention_prefix.text_attention.attention.to_v", "attn2.to_v"),
        ("attention_prefix.text_attention.attention.to_out", "attn2.to_out.0"),
        ("attention_prefix.text_attention.attention.to_gate", "attn2.to_gate_logits"),
        ("feed_forward.proj_in", "ff.net.0.proj"),
        ("feed_forward.proj_out", "ff.net.2"),
    )
    tensors: dict[str, torch.Tensor] = {}
    bank_state = bank.state_dict()
    for block_id, parameters in bank_state.items():
        prefix = f"diffusion_model.transformer_blocks.{block_id}."
        expected = {name for name in parameters if name.endswith(".lora_A.weight") or name.endswith(".lora_B.weight")}
        mapped = set()
        for source, target in mappings:
            for factor in ("lora_A", "lora_B"):
                source_key = f"{source}.{factor}.weight"
                if source_key not in parameters:
                    continue
                mapped.add(source_key)
                target_key = f"{prefix}{target}.{factor}.weight"
                if target_key in tensors:
                    raise RuntimeError(f"duplicate_adapter_tensor:{target_key}")
                tensors[target_key] = parameters[source_key].detach().cpu().contiguous()
                if factor == "lora_A":
                    tensors[f"{prefix}{target}.alpha"] = torch.tensor(float(alpha), dtype=torch.float32)
        if mapped != expected:
            raise RuntimeError(f"unmapped_lora_parameters:block={block_id}:names={sorted(expected - mapped)[:5]}")
    if not tensors:
        raise RuntimeError("no_lora_tensors_exported")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    save_file(tensors, str(temporary), metadata={
        "format": "pt", "library": "Sulphur2 still-image LoRA trainer",
        "rank": str(int(rank)), "alpha": str(float(alpha)),
        "target": "video_transformer_blocks",
    })
    os.replace(temporary, path)
    return len(tensors)
def snapshot_base_path(path: Path) -> Path:
    """Normalize a numbered snapshot filename to its common filename prefix."""
    import re
    stem = re.sub(r"_\d{3,}$", "", path.stem)
    return path.with_name(stem + path.suffix)


def next_snapshot_pair_paths(adapter_base: Path, checkpoint_base: Path,
                             start_index: int) -> tuple[Path, Path, int]:
    """Choose one unused shared index for an adapter/checkpoint pair."""
    adapter_base.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_base.parent.mkdir(parents=True, exist_ok=True)
    index = max(1, int(start_index))
    while True:
        adapter_path = adapter_base.with_name(f"{adapter_base.stem}_{index:03d}{adapter_base.suffix}")
        checkpoint_path = checkpoint_base.with_name(f"{checkpoint_base.stem}_{index:03d}{checkpoint_base.suffix}")
        if not adapter_path.exists() and not checkpoint_path.exists():
            return adapter_path, checkpoint_path, index
        index += 1


def next_available_snapshot_index(adapter_base: Path, checkpoint_base: Path,
                                  start_index: int) -> int:
    return next_snapshot_pair_paths(adapter_base, checkpoint_base, start_index)[2]


def highest_existing_snapshot_index(*bases: Path) -> int:
    """Return the highest numeric suffix across the adapter/checkpoint series."""
    import re

    highest = 0
    for base in bases:
        if base.parent.is_dir():
            pattern = re.compile(
                rf"^{re.escape(base.stem)}_(\d{{3,}}){re.escape(base.suffix)}$",
                re.IGNORECASE,
            )
            try:
                for path in base.parent.iterdir():
                    match = pattern.fullmatch(path.name)
                    if path.is_file() and match:
                        highest = max(highest, int(match.group(1)))
            except OSError:
                continue
    return highest


def retain_training_state_checkpoints(
    checkpoint_base: Path,
    keep_last: int,
    *,
    selected_checkpoint: Path | None = None,
    selected_index: int | None = None,
    newly_saved: Path | None = None,
) -> dict:
    """Retain numbered resume checkpoints for the selected filename prefix."""
    import re

    keep_last = int(keep_last)
    if keep_last < 1:
        raise ValueError("keep_last_training_states_must_be_at_least_one")
    if checkpoint_base.suffix.lower() != ".pt":
        return {"retained": 0, "removed": [], "errors": []}

    numbered_pattern = re.compile(
        rf"^{re.escape(checkpoint_base.stem)}_(\d{{3,}}){re.escape(checkpoint_base.suffix)}$",
        re.IGNORECASE,
    )
    candidates: dict[Path, int] = {}
    if checkpoint_base.parent.is_dir():
        try:
            for path in checkpoint_base.parent.iterdir():
                if path.is_file():
                    match = numbered_pattern.fullmatch(path.name)
                    if match:
                        candidates[path] = int(match.group(1))
        except OSError as exc:
            return {"retained": 0, "removed": [], "errors": [f"scan:{type(exc).__name__}:{exc}"]}

    # Include a renamed, unnumbered resume file as the seed of its new series.
    if selected_checkpoint is not None and selected_checkpoint.is_file():
        candidates.setdefault(selected_checkpoint, max(0, int(selected_index or 0)))

    if newly_saved is not None and newly_saved.is_file():
        match = numbered_pattern.fullmatch(newly_saved.name)
        if match:
            candidates[newly_saved] = int(match.group(1))

    def checkpoint_sort_key(item):
        path, index = item
        try:
            modified = path.stat().st_mtime_ns
        except OSError:
            modified = 0
        return index, modified, path.name

    ordered = sorted(candidates.items(), key=checkpoint_sort_key)
    keep_paths = {path for path, _ in ordered[-keep_last:]}
    if newly_saved is not None and newly_saved.is_file() and newly_saved not in keep_paths:
        keep_paths.add(newly_saved)
        if len(keep_paths) > keep_last:
            oldest = next(path for path, _ in ordered if path in keep_paths and path != newly_saved)
            keep_paths.remove(oldest)

    removed: list[str] = []
    errors: list[str] = []
    for path, _ in ordered:
        if path in keep_paths:
            continue
        try:
            path.unlink()
            removed.append(str(path))
        except OSError as exc:
            errors.append(f"{path.name}:{type(exc).__name__}:{exc}")
    return {"retained": len(keep_paths), "removed": removed, "errors": errors}


def retain_adapter_snapshots(adapter_base: Path, keep_last: int, *, newly_saved: Path | None = None) -> dict:
    """Retain the newest numbered inference adapters for this adapter prefix."""
    import re
    keep_last = int(keep_last)
    if keep_last < 1:
        raise ValueError("keep_last_adapters_must_be_at_least_one")
    if adapter_base.suffix.lower() != ".safetensors":
        return {"retained": 0, "removed": [], "errors": []}
    pattern = re.compile(rf"^{re.escape(adapter_base.stem)}_(\d{{3,}}){re.escape(adapter_base.suffix)}$", re.IGNORECASE)
    candidates = {}
    if adapter_base.parent.is_dir():
        try:
            for path in adapter_base.parent.iterdir():
                if path.is_file():
                    match = pattern.fullmatch(path.name)
                    if match:
                        candidates[path] = int(match.group(1))
        except OSError as exc:
            return {"retained": 0, "removed": [], "errors": [f"scan:{type(exc).__name__}:{exc}"]}
    if newly_saved is not None and newly_saved.is_file():
        match = pattern.fullmatch(newly_saved.name)
        if match:
            candidates[newly_saved] = int(match.group(1))
    ordered = sorted(candidates.items(), key=lambda item: (item[1], item[0].name))
    keep_paths = {path for path, _ in ordered[-keep_last:]}
    removed, errors = [], []
    for path, _ in ordered:
        if path in keep_paths:
            continue
        try:
            path.unlink()
            removed.append(str(path))
        except OSError as exc:
            errors.append(f"{path.name}:{type(exc).__name__}:{exc}")
    return {"retained": len(keep_paths), "removed": removed, "errors": errors}


def save_training_checkpoint(path: Path, *, bank, optimizer, epoch: int,
                            next_group_index: int, order: list[int] | None,
                            optimizer_updates: int, micro_steps: int,
                            rolling: deque, config: dict, dataset_images: list[str],
                            snapshot_index: int) -> None:
    """Atomically persist a complete optimizer-boundary resume point."""
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "format_version": 2,
        "bank": bank.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": epoch,
        "next_group_index": next_group_index,
        "order": order,
        "optimizer_updates": optimizer_updates,
        "micro_steps": micro_steps,
        "snapshot_index": snapshot_index,
        "rolling_losses": list(rolling),
        "python_rng_state": random.getstate(),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_states": torch.cuda.get_rng_state_all(),
        "config": config,
        "dataset_images": list(dataset_images),
    }
    temporary = path.with_name(path.name + ".tmp")
    torch.save(checkpoint, temporary)
    os.replace(temporary, path)


def _migrate_legacy_gate_checkpoint(checkpoint: dict, *, bank, optimizer) -> None:
    """Remove only the two old gate LoRAs and their AdamW slots, preserving all other state."""
    saved_bank = checkpoint.get("bank")
    if not isinstance(saved_bank, dict):
        raise ValueError("legacy_checkpoint_bank_missing_or_invalid")
    current_bank = bank.state_dict()
    if set(saved_bank) != set(current_bank):
        raise ValueError("legacy_gate_migration_block_ids_mismatch")

    removed_names_by_block = {}
    flattened_names = []
    for block_id, old_parameters in saved_bank.items():
        if not isinstance(old_parameters, dict):
            raise ValueError("legacy_checkpoint_block_parameters_invalid")
        gate_names = [name for name in old_parameters if ".to_gate." in name]
        # Each of the two gates must have exactly its A and B factor.
        expected_gate_names = {
            "attention_prefix.self_attention.to_gate.lora_A.weight",
            "attention_prefix.self_attention.to_gate.lora_B.weight",
            "attention_prefix.text_attention.attention.to_gate.lora_A.weight",
            "attention_prefix.text_attention.attention.to_gate.lora_B.weight",
        }
        if set(gate_names) != expected_gate_names:
            raise ValueError(f"legacy_gate_migration_unexpected_gate_layout:block={block_id}")
        filtered = {name: value for name, value in old_parameters.items() if name not in expected_gate_names}
        if set(filtered) != set(current_bank[block_id]):
            raise ValueError(f"legacy_gate_migration_parameter_layout_mismatch:block={block_id}")
        for name, value in filtered.items():
            target = current_bank[block_id][name]
            if not isinstance(value, torch.Tensor) or value.shape != target.shape or value.dtype != target.dtype:
                raise ValueError(f"legacy_gate_migration_tensor_mismatch:block={block_id}:name={name}")
        saved_bank[block_id] = filtered
        removed_names_by_block[block_id] = expected_gate_names
        flattened_names.extend((block_id, name) for name in old_parameters)

    saved_optimizer = checkpoint.get("optimizer")
    if not isinstance(saved_optimizer, dict):
        raise ValueError("legacy_checkpoint_optimizer_missing_or_invalid")
    groups = saved_optimizer.get("param_groups")
    states = saved_optimizer.get("state")
    if not isinstance(groups, list) or len(groups) != 1 or not isinstance(states, dict):
        raise ValueError("legacy_gate_migration_optimizer_layout_unsupported")
    old_ids = groups[0].get("params")
    if not isinstance(old_ids, list) or len(old_ids) != len(flattened_names):
        raise ValueError("legacy_gate_migration_optimizer_parameter_count_mismatch")

    removed_ids = set()
    for parameter_id, (block_id, name) in zip(old_ids, flattened_names):
        if name in removed_names_by_block[block_id]:
            removed_ids.add(parameter_id)
    if len(removed_ids) != 4 * len(saved_bank):
        raise ValueError("legacy_gate_migration_optimizer_gate_count_mismatch")
    groups[0]["params"] = [parameter_id for parameter_id in old_ids if parameter_id not in removed_ids]
    for parameter_id in removed_ids:
        states.pop(parameter_id, None)
    expected_count = sum(len(values) for values in current_bank.values())
    if len(groups[0]["params"]) != expected_count:
        raise ValueError("legacy_gate_migration_optimizer_parameter_count_after_filter_mismatch")
    checkpoint["gate_lora_migration"] = {
        "removed_gate_factors": len(removed_ids),
        "blocks": len(saved_bank),
    }


def load_training_checkpoint(path: Path, *, bank, optimizer, expected_config: dict,
                             expected_images: list[str], device: torch.device,
                             migrate_legacy_gates: bool = False) -> dict:
    """Restore state; permit append-only dataset growth and opt-in legacy gate migration."""
    if not path.is_file():
        raise FileNotFoundError(f"resume_checkpoint_not_found:{path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    version = checkpoint.get("format_version")
    if version not in (1, 2):
        raise ValueError("unsupported_training_checkpoint_format")
    saved_config = checkpoint.get("config", {})
    if version == 1:
        saved_images = list(saved_config.get("images", []))
        comparable_config = {key: value for key, value in saved_config.items() if key != "images"}
    else:
        saved_images = list(checkpoint.get("dataset_images", []))
        comparable_config = saved_config
    migrated = False
    if comparable_config != expected_config:
        legacy_config = dict(expected_config)
        legacy_config.pop("lora_target_profile", None)
        if not migrate_legacy_gates or comparable_config != legacy_config:
            raise ValueError("resume_checkpoint_training_config_mismatch")
        _migrate_legacy_gate_checkpoint(checkpoint, bank=bank, optimizer=optimizer)
        backup_path = path.with_name(path.name + ".pre_gate_migration.bak")
        if backup_path.exists():
            if not backup_path.is_file() or not __import__("filecmp").cmp(path, backup_path, shallow=False):
                raise FileExistsError(f"legacy_checkpoint_backup_already_exists_and_differs:{backup_path}")
        else:
            shutil.copy2(path, backup_path)
        checkpoint["gate_lora_backup_path"] = str(backup_path)
        migrated = True
    if not set(saved_images).issubset(set(expected_images)):
        raise ValueError("resume_dataset_must_keep_all_previous_images; additions_are_allowed")
    checkpoint["dataset_extended"] = len(expected_images) > len(saved_images)
    checkpoint["snapshot_index"] = int(checkpoint.get("snapshot_index", checkpoint.get("optimizer_updates", 0)))
    bank.load_state_dict(checkpoint["bank"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    random.setstate(checkpoint["python_rng_state"])
    torch.set_rng_state(checkpoint["torch_rng_state"])
    torch.cuda.set_rng_state_all(checkpoint["cuda_rng_states"])
    checkpoint["gate_lora_migrated"] = migrated
    return checkpoint



def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--gguf", type=Path, default=None)
    parser.add_argument("--latents-dir", type=Path, default=ROOT / "cached_latents")
    parser.add_argument("--conditioning-dir", type=Path, default=ROOT / "cached_conditioning")
    parser.add_argument("--vae", type=Path, default=VIDEO_VAE)
    parser.add_argument("--gemma", type=Path, default=GEMMA_GGUF)
    parser.add_argument("--projection", type=Path, default=CONNECTOR_PROJECTION)
    parser.add_argument("--width", type=int, default=768)
    parser.add_argument("--height", type=int, default=768)
    parser.add_argument("--limit", type=int, default=20,
                        help="Maximum sorted dataset records; default trains on the first 20 only.")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--gradient-accumulation", type=int, default=1,
                        help="Number of sequential single-image microsteps per optimizer update.")
    parser.add_argument("--blocks", nargs="+", type=int, default=list(range(48)),
                        help="Video block IDs to train; defaults to all 48 Sulphur 2 video transformer blocks.")
    parser.add_argument("--rank", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--trim-interval", type=int, default=7)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--loss-log", type=Path, default=ROOT / "training_runs" / "loss_history.csv")
    parser.add_argument("--checkpoint", type=Path,
                        default=ROOT / "training_runs" / "checkpoints" / "training_state_001.pt",
                        help="Snapshot filename/prefix; with --resume, select the exact checkpoint file.")
    parser.add_argument("--keep-last-states", type=int, default=3,
                        help="Number of newest resume-state .pt checkpoints to retain (default: 3).")
    parser.add_argument("--keep-last-adapters", type=int, default=10,
                        help="Number of newest inference .safetensors adapters to retain (default: 10).")
    parser.add_argument("--adapter", type=Path,
                        default=ROOT / "training_runs" / "adapters" / "adapter_001.safetensors",
                        help="Adapter snapshot filename/prefix; paired checkpoint uses the same index.")
    parser.add_argument("--resume", action="store_true",
                        help="Resume from --checkpoint, restoring LoRA, AdamW and RNG state.")
    parser.add_argument("--migrate-legacy-gate-checkpoint", action="store_true",
                        help="Opt in to resume an older checkpoint by removing only its two gate LoRAs and matching AdamW state.")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("cuda_required")
    if args.epochs < 1 or args.gradient_accumulation < 1 or args.limit < 0:
        raise ValueError("epochs_and_gradient_accumulation_must_be_positive_limit_nonnegative")
    if args.keep_last_states < 1:
        raise ValueError("keep_last_training_states_must_be_at_least_one")
    if args.keep_last_adapters < 1:
        raise ValueError("keep_last_inference_adapters_must_be_at_least_one")
    if args.width < 32 or args.height < 32 or args.width % 32 or args.height % 32:
        raise ValueError("width_and_height_must_be_positive_multiples_of_32")

    gguf_path = resolve_gguf(args.gguf)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()

    records = load_cached_records(args, gguf_path)

    def progress(stage, *values, **fields):
        memory = {
            "ram_rss_bytes": int(psutil.Process(os.getpid()).memory_info().rss),
            "vram_allocated_bytes": int(torch.cuda.memory_allocated(device)),
            "vram_reserved_bytes": int(torch.cuda.memory_reserved(device)),
        }
        if stage == "block_reload":
            block_id, completed, total, phase, reload_total = values
            payload = {
                "event": "block_progress", "stage": phase, "block_id": block_id,
                "completed": completed, "total": total,
                "percent": round(100.0 * completed / max(1, total), 2),
                "reload_calls_total": reload_total, **memory,
            }
        elif stage == "working_set_trim":
            block_id, count, interval, phase, before, after = values
            payload = {
                "event": "block_progress", "stage": stage, "block_id": block_id,
                "trim_events": count, "trim_interval": interval, "phase": phase,
                "rss_before_trim_bytes": before, "rss_after_trim_bytes": after,
                "rss_released_bytes": max(0, before - after), **memory,
            }
        elif stage in ("bank_initialization_started", "bank_initialization_complete"):
            block_id, completed, total = values
            payload = {
                "event": "block_progress", "stage": stage, "block_id": block_id,
                "completed": completed, "total": total,
                "percent": round(100.0 * completed / max(1, total), 2),
                **memory,
            }
        else:
            payload = {"event": "block_progress", "stage": stage, **fields, **memory}
        print(json.dumps(payload, separators=(",", ":")), flush=True)

    bank = StreamingVideoLoRABank(
        gguf_path, block_ids=args.blocks, rank=args.rank, alpha=float(args.rank),
        compute_dtype=torch.float16, progress_callback=progress,
        trim_interval=args.trim_interval,
    )
    output_head = GGUFVideoOutputHead(gguf_path, device=device, compute_dtype=torch.float16)
    optimizer = torch.optim.AdamW(list(bank.parameters()), lr=args.lr, weight_decay=0.0)

    args.loss_log.parent.mkdir(parents=True, exist_ok=True)
    write_header = not args.loss_log.exists() or args.loss_log.stat().st_size == 0
    rolling = deque(maxlen=10)
    optimizer_updates = 0
    micro_steps = 0
    start_epoch = 1
    resume_order = None
    resume_group_index = 0
    dataset_images = [record["image"] for record in records]
    checkpoint_config = {
        "dataset_root": str(args.dataset_root.resolve()),
        "gguf": file_fingerprint(gguf_path),
        "blocks": list(args.blocks),
        "rank": args.rank,
        "width": args.width,
        "height": args.height,
        "gradient_accumulation": args.gradient_accumulation,
        "learning_rate": args.lr,
        "lora_target_profile": "attention_qkvo_with_frozen_gates_and_trainable_ffn",
        "trim_interval": args.trim_interval,
        "seed": args.seed,
    }
    adapter_base = snapshot_base_path(args.adapter)
    checkpoint_base = snapshot_base_path(args.checkpoint)
    next_snapshot_index = max(
        next_available_snapshot_index(adapter_base, checkpoint_base, 1),
        highest_existing_snapshot_index(adapter_base, checkpoint_base) + 1,
    )
    last_checkpoint_path = None
    last_adapter_path = None
    resume_checkpoint_seed_index = None
    gate_lora_migrated = False
    gate_lora_migration = None
    gate_lora_backup_path = None
    if args.resume:
        saved = load_training_checkpoint(
            args.checkpoint, bank=bank, optimizer=optimizer,
            expected_config=checkpoint_config, expected_images=dataset_images,
            device=device, migrate_legacy_gates=args.migrate_legacy_gate_checkpoint,
        )
        # The checkpoint contains a second full CPU copy of the LoRA bank and
        # AdamW state. The bank/optimizer have already restored their own state;
        # retain only the small resume cursor and counters, not the loaded tensors.
        start_epoch = int(saved["epoch"])
        optimizer_updates = int(saved["optimizer_updates"])
        micro_steps = int(saved["micro_steps"])
        rolling.extend(float(value) for value in saved["rolling_losses"])
        dataset_extended = bool(saved["dataset_extended"])
        saved_snapshot_index = int(saved["snapshot_index"])
        resume_checkpoint_seed_index = saved_snapshot_index
        saved_next_group_index = int(saved["next_group_index"])
        saved_order = saved["order"]
        # Copy small event metadata before releasing the large checkpoint object.
        gate_lora_migrated = bool(saved.get("gate_lora_migrated", False))
        gate_lora_migration = saved.get("gate_lora_migration")
        gate_lora_backup_path = saved.get("gate_lora_backup_path")
        del saved
        gc.collect()
        if dataset_extended:
            # A saved order/cursor is invalid for a larger dataset; start a fresh shuffle.
            resume_group_index = 0
            resume_order = None
        else:
            resume_group_index = saved_next_group_index
            resume_order = saved_order
        next_snapshot_index = next_available_snapshot_index(
            adapter_base, checkpoint_base,
            max(next_snapshot_index, saved_snapshot_index + 1),
        )
        last_checkpoint_path = args.checkpoint
        print(json.dumps({
            "event": "block_progress", "stage": "checkpoint_resumed",
            "checkpoint": str(args.checkpoint.resolve()), "epoch": start_epoch,
            "next_group_index": resume_group_index,
            "dataset_extended": dataset_extended,
            "dataset_records": len(dataset_images),
            "optimizer_step": optimizer_updates, "micro_step": micro_steps,
            "next_snapshot_index": next_snapshot_index,
            "gate_lora_migrated": gate_lora_migrated,
            "gate_lora_migration": gate_lora_migration,
            "gate_lora_backup_path": gate_lora_backup_path,
        }, separators=(",", ":")), flush=True)

    with args.loss_log.open("a", newline="", encoding="utf-8") as log_file:
        writer = csv.DictWriter(log_file, fieldnames=[
            "epoch", "optimizer_step", "micro_step", "image", "loss",
            "rolling_loss_10", "sigma", "timestep", "token_count",
        ])
        if write_header:
            writer.writeheader()
            log_file.flush()

        for epoch in range(start_epoch, args.epochs + 1):
            if epoch == start_epoch and resume_order is not None:
                order = list(resume_order)
            else:
                order = list(range(len(records)))
                random.shuffle(order)
            groups = [
                order[i:i + args.gradient_accumulation]
                for i in range(0, len(order), args.gradient_accumulation)
            ]
            first_group = resume_group_index if epoch == start_epoch else 0
            for group_index in range(first_group, len(groups)):
                group = groups[group_index]
                optimizer.zero_grad(set_to_none=True)
                group_results = []
                for index in group:
                    sample = records[index]
                    print(json.dumps({
                        "event": "block_progress", "stage": "training_sample_started",
                        "epoch": epoch, "optimizer_step": optimizer_updates + 1,
                        "micro_step": micro_steps + 1, "image": sample["image"],
                        "ram_rss_bytes": int(psutil.Process(os.getpid()).memory_info().rss),
                        "vram_allocated_bytes": int(torch.cuda.memory_allocated(device)),
                        "vram_reserved_bytes": int(torch.cuda.memory_reserved(device)),
                    }, separators=(",", ":")), flush=True)
                    result = run_still_image_training_step(
                        gguf_path=gguf_path,
                        image_latent=sample["latent"],
                        projected_text_context=sample["context"],
                        bank=bank, optimizer=optimizer, output_head=output_head,
                        device=device, block_ids=args.blocks, progress_callback=progress,
                        zero_grad=False, optimizer_step=False,
                        loss_scale=1.0 / len(group),
                    )
                    micro_steps += 1
                    rolling.append(result.loss)
                    group_results.append(result)
                    writer.writerow({
                        "epoch": epoch,
                        "optimizer_step": optimizer_updates + 1,
                        "micro_step": micro_steps,
                        "image": sample["image"],
                        "loss": f"{result.loss:.8f}",
                        "rolling_loss_10": f"{sum(rolling) / len(rolling):.8f}",
                        "sigma": f"{result.sigma:.8f}",
                        "timestep": result.timestep,
                        "token_count": result.token_count,
                    })
                    log_file.flush()
                    print(json.dumps({
                        "event": "block_progress", "stage": "training_progress", "epoch": epoch,
                        "optimizer_step": optimizer_updates + 1,
                        "micro_step": micro_steps, "micro_steps_in_update": len(group),
                        "image": sample["image"], "loss": result.loss,
                        "rolling_loss_10": sum(rolling) / len(rolling),
                        "sigma": result.sigma, "timestep": result.timestep,
                        "token_count": result.token_count,
                        "ram_rss_bytes": int(psutil.Process(os.getpid()).memory_info().rss),
                        "vram_allocated_bytes": int(torch.cuda.memory_allocated(device)),
                        "vram_reserved_bytes": int(torch.cuda.memory_reserved(device)),
                    }, separators=(",", ":")), flush=True)

                optimizer.step()
                optimizer_updates += 1
                next_epoch = epoch
                next_group_index = group_index + 1
                next_order = order
                if next_group_index >= len(groups):
                    next_epoch = epoch + 1
                    next_group_index = 0
                    next_order = None
                adapter_path, checkpoint_path, snapshot_index = next_snapshot_pair_paths(
                    adapter_base, checkpoint_base, next_snapshot_index,
                )
                adapter_tensor_count = export_lora_safetensors(
                    adapter_path, bank=bank, rank=args.rank, alpha=float(args.rank),
                )
                last_adapter_path = adapter_path
                adapter_retention = retain_adapter_snapshots(
                    adapter_base, args.keep_last_adapters, newly_saved=adapter_path,
                )
                print(json.dumps({
                    "event": "block_progress", "stage": "adapter_retention",
                    "keep_last_adapters": args.keep_last_adapters,
                    "retained_adapters": adapter_retention["retained"],
                    "removed_adapters": [Path(value).name for value in adapter_retention["removed"]],
                    "retention_errors": adapter_retention["errors"],
                }, separators=(",", ":")), flush=True)
                save_training_checkpoint(
                    checkpoint_path, bank=bank, optimizer=optimizer,
                    epoch=next_epoch, next_group_index=next_group_index,
                    order=next_order, optimizer_updates=optimizer_updates,
                    micro_steps=micro_steps, rolling=rolling,
                    config=checkpoint_config, dataset_images=dataset_images,
                    snapshot_index=snapshot_index,
                )
                next_snapshot_index = snapshot_index + 1
                last_checkpoint_path = checkpoint_path
                retention = retain_training_state_checkpoints(
                    checkpoint_base,
                    args.keep_last_states,
                    selected_checkpoint=args.checkpoint if args.resume else None,
                    selected_index=resume_checkpoint_seed_index,
                    newly_saved=checkpoint_path,
                )
                print(json.dumps({
                    "event": "block_progress", "stage": "checkpoint_retention",
                    "keep_last_states": args.keep_last_states,
                    "retained_checkpoints": retention["retained"],
                    "removed_checkpoints": [Path(value).name for value in retention["removed"]],
                    "retention_errors": retention["errors"],
                }, separators=(",", ":")), flush=True)
                print(json.dumps({
                    "event": "block_progress", "stage": "optimizer_update_complete", "epoch": epoch,
                    "optimizer_step": optimizer_updates,
                    "micro_steps": len(group),
                    "mean_group_loss": sum(item.loss for item in group_results) / len(group_results),
                    "checkpoint": str(checkpoint_path.resolve()),
                    "adapter": str(adapter_path.resolve()),
                    "snapshot_index": snapshot_index,
                    "adapter_tensor_count": adapter_tensor_count,
                }, separators=(",", ":")), flush=True)
            resume_group_index = 0
            resume_order = None

    torch.cuda.synchronize(device)
    result = {
        "status": "ok", "test": "train_cached_still_image_dataset",
        "dataset_root": str(args.dataset_root.resolve()),
        "records": len(records), "epochs": args.epochs,
        "micro_steps": micro_steps, "optimizer_updates": optimizer_updates,
        "gradient_accumulation": args.gradient_accumulation,
        "blocks": args.blocks, "trainable_parameters": sum(p.numel() for p in bank.parameters()),
        "loss_log": str(args.loss_log.resolve()),
        "checkpoint_prefix": str(checkpoint_base.resolve()),
        "latest_checkpoint": str(last_checkpoint_path.resolve()) if last_checkpoint_path else None,
        "adapter_prefix": str(adapter_base.resolve()),
        "latest_adapter": str(last_adapter_path.resolve()) if last_adapter_path else None,
        "working_set_trim_interval": args.trim_interval,
        "working_set_trim_events": bank.trim_events,
        "keep_last_training_states": args.keep_last_states,
        "keep_last_inference_adapters": args.keep_last_adapters,
        "peak_vram_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
        "peak_vram_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
        "ram_rss_bytes": int(psutil.Process(os.getpid()).memory_info().rss),
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "scope": "cached_cpu_fp32_latents_and_contexts; sequential_single_image_microsteps; gradient_accumulation; video_only_lora",
    }
    print(json.dumps(result, separators=(",", ":")))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(json.dumps({
            "status": "error", "test": "train_cached_still_image_dataset",
            "error_type": type(error).__name__, "error": str(error)[:300],
        }, separators=(",", ":")))
        raise SystemExit(1)