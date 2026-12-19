"""Frozen LTX-2.3 Gemma-to-video-context conditioning for still-image training.

Read TODO.md and dev_notes.md before changing this module. The reference
architecture is vendored under inference/lite_video/conditioning; this module
keeps only the video branch because trainer audio is out of scope.
"""
from __future__ import annotations

import ctypes
import gc
import html
import math
import os
import re
import time
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F
from gguf import GGUFReader, dequantize
from llama_cpp import Llama, llama_cpp as llama_binding
from safetensors import safe_open

from inference.lite_video.management.settings import (
    CONNECTOR_PROJECTION,
    GEMMA_GGUF,
    GEMMA_N_BATCH,
    GEMMA_N_CTX,
    GEMMA_N_GPU_LAYERS,
    LTX_GGUF,
)

GEMMA_LAYERS = 49
GEMMA_WIDTH = 3840
FEATURE_WIDTH = GEMMA_LAYERS * GEMMA_WIDTH
VIDEO_CONFIG = {
    "prefix": "video_embeddings_connector",
    "width": 4096,
    "heads": 32,
    "head_dim": 128,
}


def _emit(callback: Callable | None, stage: str, **fields) -> None:
    if callback is not None:
        callback(stage, **fields)


def _clean_prompt(prompt: str) -> str:
    value = html.unescape(html.unescape(str(prompt)))
    try:
        import ftfy
        value = ftfy.fix_text(value)
    except ImportError:
        pass
    return re.sub(r"\s+", " ", value).strip()


def _capture_gemma_features(
    prompt: str,
    gemma_path: str | Path,
    gpu_layers: int,
    progress_callback: Callable | None = None,
) -> tuple[torch.Tensor, int]:
    prompt = _clean_prompt(prompt)
    if not prompt:
        raise ValueError("prompt_must_not_be_empty")
    path = Path(gemma_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Gemma GGUF not found: {path}")
    if not hasattr(llama_binding, "llama_get_gemma3_layer_outputs"):
        raise RuntimeError("installed_llama_cpp_missing_gemma3_layer_capture_api")

    n_ctx = max(512, int(GEMMA_N_CTX))
    n_batch = max(1, int(GEMMA_N_BATCH))
    started = time.perf_counter()
    _emit(progress_callback, "gemma_load_start", n_ctx=n_ctx, n_batch=n_batch,
          gpu_layers=int(gpu_layers))
    llm = Llama(
        model_path=str(path),
        n_gpu_layers=int(gpu_layers),
        n_ctx=n_ctx,
        n_batch=n_batch,
        logits_all=True,
        use_mmap=True,
        verbose=False,
    )
    try:
        tokens = llm.tokenize(prompt.encode("utf-8"), add_bos=True)
        if not tokens:
            raise RuntimeError("gemma_tokenizer_returned_no_tokens")
        if len(tokens) > n_ctx:
            raise ValueError(f"prompt_tokens_exceed_gemma_context:{len(tokens)}/{n_ctx}")
        chunks: list[np.ndarray] = []
        for chunk_index, start in enumerate(range(0, len(tokens), n_batch), start=1):
            chunk = tokens[start:start + n_batch]
            llm.eval(chunk)
            n_layers = ctypes.c_int32()
            n_tokens = ctypes.c_int32()
            n_embd = ctypes.c_int32()
            pointer = llama_binding.llama_get_gemma3_layer_outputs(
                llm._ctx.ctx,
                ctypes.byref(n_layers),
                ctypes.byref(n_tokens),
                ctypes.byref(n_embd),
            )
            actual = (n_layers.value, n_tokens.value, n_embd.value)
            expected = (GEMMA_LAYERS, len(chunk), GEMMA_WIDTH)
            if not pointer or actual != expected:
                raise RuntimeError(f"gemma_capture_shape_mismatch:{actual};expected:{expected}")
            raw = np.ctypeslib.as_array(
                pointer, shape=(n_layers.value * n_tokens.value * n_embd.value,)
            )
            captured = raw.reshape(n_tokens.value, n_layers.value, n_embd.value).copy()
            del raw
            if not np.isfinite(captured).all():
                raise RuntimeError("gemma_capture_contains_nan_or_inf")
            chunks.append(captured)
            _emit(progress_callback, "gemma_capture_chunk",
                  chunk=chunk_index, chunks_total=math.ceil(len(tokens) / n_batch),
                  tokens_captured=min(start + len(chunk), len(tokens)),
                  tokens_total=len(tokens))
        states = np.concatenate(chunks, axis=0)
        del chunks
        native = torch.from_numpy(states).to(dtype=torch.bfloat16)
        del states
        hidden = native.permute(0, 2, 1).unsqueeze(0).contiguous()
        del native
        variance = torch.mean(hidden.square(), dim=2, keepdim=True)
        normalized = hidden * torch.rsqrt(variance + 1e-6)
        features = normalized.reshape(1, len(tokens), FEATURE_WIDTH).contiguous()
        del hidden, variance, normalized
        if not bool(torch.isfinite(features).all().item()):
            raise RuntimeError("gemma_feature_preparation_non_finite")
        _emit(progress_callback, "gemma_capture_complete", token_count=len(tokens),
              feature_shape=list(features.shape), elapsed_seconds=round(time.perf_counter()-started, 4))
        return features, len(tokens)
    finally:
        llm.close()
        del llm
        gc.collect()


def _trim_process_working_set() -> bool:
    if os.name != "nt":
        return False
    from ctypes import wintypes
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.EmptyWorkingSet.argtypes = [wintypes.HANDLE]
    psapi.EmptyWorkingSet.restype = wintypes.BOOL
    if not psapi.EmptyWorkingSet(kernel32.GetCurrentProcess()):
        raise ctypes.WinError(ctypes.get_last_error())
    return True


def _connector_trim(
    block_index: int,
    progress_callback: Callable | None,
    blocks_total: int = 8,
) -> None:
    if (block_index + 1) % 7 != 0 and block_index + 1 != blocks_total:
        return
    gc.collect()
    # Deliberately do not call torch.cuda.empty_cache(); the allocator can reuse
    # freed connector-block storage on the next streamed block.
    _trim_process_working_set()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    _emit(progress_callback, "connector_block_complete",
          block_id=block_index, completed=block_index + 1, total=blocks_total)


def _aggregate_video_projection(
    safetensors_file,
    features: torch.Tensor,
    progress_callback: Callable | None,
) -> torch.Tensor:
    if not torch.cuda.is_available():
        raise RuntimeError("cuda_required_for_ltx23_video_text_projection")
    cfg = VIDEO_CONFIG
    prefix = "text_embedding_projection.video_aggregate_embed"
    weight_slice = safetensors_file.get_slice(prefix + ".weight")
    shape = tuple(int(v) for v in weight_slice.get_shape())
    if shape != (cfg["width"], FEATURE_WIDTH):
        raise ValueError(f"video_aggregate_weight_shape_mismatch:{shape}")
    bias = safetensors_file.get_tensor(prefix + ".bias")
    if tuple(bias.shape) != (cfg["width"],) or bias.dtype != torch.bfloat16:
        raise ValueError("video_aggregate_bias_shape_or_dtype_mismatch")
    if weight_slice[0:1, 0:1].dtype != torch.bfloat16:
        raise TypeError("video_aggregate_weight_must_be_bf16")

    started = time.perf_counter()
    x = features.to(device="cuda", dtype=torch.float32)
    x.mul_(math.sqrt(cfg["width"] / GEMMA_WIDTH))
    output = torch.zeros((x.shape[0], x.shape[1], cfg["width"]),
                         device="cuda", dtype=torch.float32)
    chunk_width = 4096
    chunks_total = math.ceil(FEATURE_WIDTH / chunk_width)
    with torch.inference_mode():
        for chunk_index, start in enumerate(range(0, FEATURE_WIDTH, chunk_width), start=1):
            stop = min(FEATURE_WIDTH, start + chunk_width)
            weight = weight_slice[:, start:stop].to(device="cuda", dtype=torch.float32)
            output.add_(F.linear(x[..., start:stop], weight))
            del weight
            _emit(progress_callback, "aggregate_projection_chunk",
                  chunk=chunk_index, chunks_total=chunks_total)
        output.add_(bias.to(device="cuda", dtype=torch.float32))
    del x, bias
    if not bool(torch.isfinite(output).all().item()):
        raise RuntimeError("video_aggregate_projection_non_finite")
    _emit(progress_callback, "aggregate_projection_complete",
          output_shape=list(output.shape),
          elapsed_seconds=round(time.perf_counter()-started, 4))
    return output


def _load_connector_block(reader, tensor_map, connector_module, block_index: int):
    cfg = VIDEO_CONFIG
    block = connector_module._TransformerBlock1D(
        cfg["width"], cfg["heads"], cfg["head_dim"],
        apply_gated_attention=True, dtype=torch.float32, device=torch.device("cpu"),
    )
    loaded = 0
    for runtime_name, parameter in block.state_dict().items():
        name = f"{cfg['prefix']}.transformer_1d_blocks.{block_index}.{runtime_name}"
        tensor = tensor_map.get(name)
        if tensor is None:
            raise KeyError(f"missing_video_connector_tensor:{name}")
        elements = int(tensor.n_elements)
        if elements * 4 > 320 * 1024 * 1024:
            raise MemoryError(f"connector_tensor_exceeds_320MiB:{name}")
        expected = (tuple(reversed([int(v) for v in tensor.shape]))
                    if parameter.ndim == 2 else tuple(int(v) for v in tensor.shape))
        if tuple(parameter.shape) != expected:
            raise ValueError(f"video_connector_tensor_shape_mismatch:{name}")
        decoded = dequantize(tensor.data, tensor.tensor_type)
        if int(decoded.size) != elements or not np.isfinite(decoded).all():
            raise ValueError(f"invalid_video_connector_tensor:{name}")
        values = np.array(decoded, copy=True).reshape(expected)
        with torch.no_grad():
            parameter.copy_(torch.from_numpy(values).to(dtype=parameter.dtype))
        del decoded, values
        loaded += 1
    if loaded != 16:
        raise RuntimeError(f"video_connector_block_loaded_{loaded}_of_16_tensors")
    return block


def encode_video_prompt_v23(
    prompt: str,
    *,
    gemma_path: str | Path = GEMMA_GGUF,
    projection_path: str | Path = CONNECTOR_PROJECTION,
    gguf_path: str | Path = LTX_GGUF,
    gpu_layers: int = GEMMA_N_GPU_LAYERS,
    progress_callback: Callable | None = None,
) -> torch.Tensor:
    """Return the frozen video text context [1,1024,4096] on CUDA."""
    if not torch.cuda.is_available():
        raise RuntimeError("cuda_required_for_ltx23_text_conditioning")
    projection_path = Path(projection_path).expanduser()
    gguf_path = Path(gguf_path).expanduser()
    if not projection_path.is_file():
        raise FileNotFoundError(f"LTX-2.3 aggregate projection not found: {projection_path}")
    if not gguf_path.is_file():
        raise FileNotFoundError(f"Sulphur 2 GGUF not found: {gguf_path}")

    total_started = time.perf_counter()
    features, gemma_tokens = _capture_gemma_features(
        prompt, gemma_path, gpu_layers, progress_callback
    )
    reader = GGUFReader(str(gguf_path), mode="r")
    tensor_map = {str(t.name): t for t in reader.tensors}
    connector_path = Path(__file__).resolve().parents[1] / "inference" / "lite_video" / "conditioning" / "embeddings_connector.py"
    import importlib.util
    spec = importlib.util.spec_from_file_location("_trainer_ltx23_embeddings_connector", connector_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("could_not_load_vendored_embeddings_connector")
    connector_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(connector_module)

    with safe_open(str(projection_path), framework="pt", device="cpu") as sf:
        metadata = sf.metadata() or {}
        if metadata.get("model_version") != "2.3.0":
            raise ValueError("aggregate_projection_model_version_must_be_2.3.0")
        projected = _aggregate_video_projection(sf, features, progress_callback)
    del features
    gc.collect()

    cfg = VIDEO_CONFIG
    connector = connector_module.StandaloneEmbeddings1DConnector(
        attention_head_dim=cfg["head_dim"], num_attention_heads=cfg["heads"],
        num_layers=0, positional_embedding_max_pos=(4096,),
        num_learnable_registers=128, apply_gated_attention=True,
        dtype=torch.float32, device=torch.device("cpu"),
    )
    register_name = f"{cfg['prefix']}.learnable_registers"
    register_tensor = tensor_map.get(register_name)
    if register_tensor is None:
        raise KeyError(f"missing_video_connector_registers:{register_name}")
    register_shape = tuple(reversed([int(v) for v in register_tensor.shape]))
    if register_shape != (128, cfg["width"]):
        raise ValueError(f"video_connector_register_shape_mismatch:{register_shape}")
    decoded = dequantize(register_tensor.data, register_tensor.tensor_type)
    if int(decoded.size) != 128 * cfg["width"] or not np.isfinite(decoded).all():
        raise ValueError("invalid_video_connector_register_payload")
    registers = np.array(decoded, copy=True).reshape(register_shape)
    with torch.no_grad():
        connector.learnable_registers.copy_(torch.from_numpy(registers))
    del decoded, registers
    if not bool(torch.isfinite(connector.learnable_registers).all().item()):
        raise RuntimeError("video_connector_registers_non_finite")

    def block_loader(index: int):
        return _load_connector_block(reader, tensor_map, connector_module, index)

    def after_block(index: int):
        _connector_trim(index, progress_callback)

    expected_tokens = math.ceil(max(1024, gemma_tokens) / 128) * 128
    with torch.inference_mode():
        conditioned, returned_mask = connector.forward_streaming(
            projected, block_loader, None, execution_device=torch.device("cuda"),
            num_layers=8, after_block=after_block,
        )
    if returned_mask is not None or tuple(conditioned.shape) != (1, expected_tokens, cfg["width"]):
        raise RuntimeError(f"video_connector_output_shape_invalid:{tuple(conditioned.shape)}")
    if conditioned.device.type != "cuda" or not bool(torch.isfinite(conditioned).all().item()):
        raise RuntimeError("video_connector_output_non_finite_or_wrong_device")
    # The connector is inference-only, but training autograd must be able to
    # save this frozen context for gradients through cross-attention LoRA.
    with torch.inference_mode(False):
        context = conditioned.detach().clone().contiguous()
    if torch.is_inference(context):
        raise RuntimeError("video_text_context_must_be_autograd_safe")
    _emit(progress_callback, "video_text_context_complete",
          context_shape=list(context.shape), gemma_token_count=gemma_tokens,
          elapsed_seconds=round(time.perf_counter()-total_started, 4))
    del projected, connector, conditioned, reader, tensor_map, connector_module
    gc.collect()
    return context
