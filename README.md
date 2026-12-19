# Sulphur 2 LoRA Trainer

Independent Python/CUDA research and development project for training LoRA adapters through frozen, CPU/mmap-resident GGUF weights.

The `trainer-dev` branch repurposes this repository as a training-engine codebase. It contains no chat application or web UI. The original `main` branch remains untouched.

## Current status

**Prototype only. Full training is not implemented.**

The first milestone is a custom quantized linear autograd operation:
- Keep quantized GGUF storage on ordinary CPU memory.
- Materialize only the active projection for its forward operation.
- Release the temporary dense matrix after forward.
- Re-materialize it during backward to calculate input gradients.
- Never calculate gradients for frozen base weights.
- Train LoRA A/B parameters in FP32.
- Verify outputs and gradients against a full-precision reference.

`trainer/linear.py` currently provides a generic autograd/LoRA wrapper with an injected dequantization callback. `trainer/gguf.py` now opens GGUF files through the same `GGUFReader` path used by the existing inference repository, keeps selected tensor data as mmap-backed NumPy views, and dequantizes only the active tensor through `gguf.quants.dequantize`. Q4_K_M is a model-level mixed quantization: each selected tensor carries its own GGUF quantization type. Real single-projection validation now checks weight+bias parity against `torch.nn.functional.linear`, propagates input gradients, and finite-difference-checks LoRA A/B gradients. This remains a projection-level proof, not a complete transformer training backward.

## Target environment

- Windows 11, Python 3.12
- Existing CUDA-enabled PyTorch environment (do not replace it)
- GTX 1650 4 GB VRAM, 16 GB system RAM
- Sulphur 2 distilled Q4_K_M GGUF; 48 paired video/audio transformer blocks

## Model assets

Defaults for the eventual local loader:
- Transformer: `models/diffusion_models/sulphur-2-distilled-Q4_K_M.gguf`
- Gemma: `models/clip/gemma-3-12b-it-Q3_K_S.gguf`
- Connector: `models/clip/ltx-2.3-22b-distilled_embeddings_connectors.safetensors`

Override paths through `SULPHUR_GGUF`, `GEMMA_GGUF`, and `LTX_CONNECTOR` when implementing the loader.

## Tests

Run the CPU reference tests:

```bash
python -m unittest discover -s tests -v
```

The CPU tests validate autograd plumbing and mmap-backed NumPy storage. `tests/test_real_gguf.py` additionally checks and dequantizes `transformer_blocks.0.attn1.to_q.weight` from the local Sulphur 2 GGUF when present; it is skipped when the model file is absent. This is a single-projection integration check, not evidence that the full transformer training backward is implemented.

Run the real-model validation from the existing `wan_312_triton32` environment:

```bash
python scripts/validate_real_projection.py
```

The runner prints concise JSON progress for GGUF loading, dequantization, forward parity, backward, finite-difference checks, then five repeated Adam updates by default. It verifies both LoRA factors actually change and reports per-step timing plus RAM/VRAM peaks, followed by one JSON result. Adjust with --steps N (1–50). Use `--device cpu` to force CPU or `--gguf PATH` to override the checkpoint. Keep `unittest` for development; this is the primary manual integration command. Do not install a different PyTorch build through this repository's dependency file.

## Current next milestone: real video self-attention

`trainer/video_attention.py` now assembles block-level video self-attention from the real GGUF q/k/v/output projections (plus the optional gate), checkpoint Q/K RMS weights, split video RoPE, and scaled dot-product attention. Each linear projection has FP32 LoRA factors over frozen mmap-backed GGUF weights.

Run the next real-model integration check:

```bash
python scripts/validate_video_self_attention.py
```

Defaults use block 0, four video tokens (1 frame × 2 × 2 latent grid), rank 2, three optimizer steps, and CUDA FP16 compute when available. The runner first compares the LoRA-wrapped zero-adapter output against a dense real-GGUF reference, then checks backward gradients and confirms optimizer updates. It reports per-step progress and RAM/VRAM measurements. Override with `--gguf PATH`, `--block N`, `--steps N`, or the geometry options. The user's GTX 1650 run passed: dense-reference max absolute error 0.0, all LoRA factors updated, peak RSS about 1.37 GB and peak CUDA allocation about 120.5 MB. This remains a video self-attention slice, not a complete transformer block.


## Current next milestone: real audio self-attention

`trainer/audio_attention.py` implements the 2048-wide, 32-head Sulphur audio self-attention path using real GGUF q/k/v/output projections, optional per-head gate, Q/K RMS normalization, causal audio patchifier timing bounds, 1D split RoPE and SDPA. The LoRA factors remain FP32 over frozen mmap-backed GGUF weights.

Run the real-GGUF forward/backward/optimizer integration check:

```bash
python scripts/validate_audio_self_attention.py
```

Defaults use block 0, eight audio tokens, rank 2, three optimizer steps and CUDA FP16 when available. The runner compares against a dense reference assembled from the same GGUF tensors, checks input/LoRA gradients and verifies every LoRA factor updates. It emits per-step memory/timing progress and one final JSON result. This milestone is implemented but **not yet hardware-validated**.

## Non-negotiable design constraints

- No Flask, Gradio, web server, browser UI or chat functionality.
- Do not dequantize the complete transformer.
- Do not pin the full GGUF in memory.
- Keep base weights frozen; only LoRA parameters are trainable.
- Stream one projection at a time where practical.
- Backward must propagate input gradients through frozen quantized weights.
- Use checkpoint/recompute across transformer blocks; do not retain all block activations.
- Preserve paired video/audio semantics and the exact LTX-2.3 conditioning and diffusion objective.
- No ComfyUI dependency.
- Do not copy or port Xyntetik implementation code; use external projects as design references only.

Read [TODO.md](TODO.md) and [dev_notes.md](dev_notes.md) before changing implementation.
