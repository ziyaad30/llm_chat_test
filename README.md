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

## Validated milestone: real video self-attention

`trainer/video_attention.py` now assembles block-level video self-attention from the real GGUF q/k/v/output projections (plus the optional gate), checkpoint Q/K RMS weights, split video RoPE, and scaled dot-product attention. Each linear projection has FP32 LoRA factors over frozen mmap-backed GGUF weights.

The user's GTX 1650 run passed: exact dense-reference parity, finite input/LoRA gradients, and nonzero updates for every q/k/v/output/gate LoRA factor. This validates only the small self-attention slice, not a complete transformer block.

```bash
python scripts/validate_video_self_attention.py
```

Defaults use block 0, four video tokens (1 frame × 2 × 2 latent grid), rank 2, three optimizer steps, and CUDA FP16 compute when available. The runner first compares the LoRA-wrapped zero-adapter output against a dense real-GGUF reference, then checks backward gradients and confirms optimizer updates. It reports per-step progress and RAM/VRAM measurements. Override with `--gguf PATH`, `--block N`, `--steps N`, or the geometry options. Peak RSS was about 1.37 GB and peak CUDA allocation about 120.5 MB. This remains a video self-attention slice, not a complete transformer block.


## Audio training scope

Audio is **not part of the LoRA training scope**. The trainer will optimize video-side LoRA parameters only. Audio remains part of the frozen model's inference/conditioning architecture where required, but no audio attention LoRA parameters, audio optimizer state, or audio training path should be added. The reference audio architecture notes are kept in `AUDIO_ARCHITECTURE_NOTES.md` for future reference only.



## Current next milestone: real video text cross-attention

`trainer/video_cross_attention.py` implements the video-query/text-context attention path from each block's `attn2`: video Q and text K/V projections, Q/K RMS normalization, 32-head scaled dot-product attention, optional per-head gate, and output projection. All adapters are video-side LoRA; text context is an input and remains free of trainable adapter parameters. No RoPE is applied. Query AdaLN, prompt K/V modulation and the gated residual are intentionally left for the following block-prefix milestone.

Run the real-GGUF forward/backward integration check:

```bash
python scripts/validate_video_text_cross_attention.py
```

Defaults use block 0, eight video query tokens, 1024 text-context tokens, rank 2, three optimizer steps and CUDA FP16 when available. The runner compares the zero-LoRA output against a dense reference, checks gradients for video queries and text context, verifies every LoRA factor updates, and reports RAM/VRAM and timings. Hardware validation is pending.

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
