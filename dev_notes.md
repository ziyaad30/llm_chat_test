# Developer notes

Read this file and TODO.md before changing code.

## Project boundary
This is an independent Python/CUDA training-engine project. The `lite_video` repository is a read-only architectural/reference comparison, not the trainer codebase. Do not add trainer implementation to that repository.

## No web application
No Flask, Gradio, web server, browser UI, chat backend, conversation database or image-upload application. This repository is for the training engine, numerical tests, command-line experiments and supporting documentation only.

## External references and provenance
Xyntetik Runner and other projects may be studied to understand algorithms, quantization layouts and training design. Do not copy or port their source code. Derive required operations and implement them independently.

## Core architecture
The frozen base remains quantized and CPU/mmap-backed. Reuse the `gguf.GGUFReader` + `gguf.quants.dequantize` path already exercised in `lite_video`; retain the reader for the lifetime of tensor views and dequantize only the active projection for forward or backward, then release the temporary dense matrix. Q4_K_M is a model-level quantization mix, not one tensor quantization type. Backward must propagate input gradients through frozen base weights but must not calculate base-weight gradients.

LoRA A/B parameters and optimizer master state should initially use FP32. Start with ordinary CPU memory; do not pin the complete model. Benchmark transfer strategies before changing this.

## Numerical correctness
Every custom backward operation needs comparison against a full-precision reference and finite-difference checks where applicable. A plausible loss curve is not a substitute for gradient validation. GGUF linear sources must pair `.weight` with the matching `.bias` when present; real projection parity tests must include both.

## Streaming and memory
The target model has 48 paired video/audio transformer blocks. Preserve streaming: do not load or dequantize the entire model. Use explicit checkpoint/recompute boundaries and reverse-order block reload during backward. Do not call torch.cuda.empty_cache() after every projection/block; measure and manage memory deliberately.

## Hardware
Target: Windows 11, Python 3.12, existing CUDA-enabled PyTorch, GTX 1650 4 GB VRAM, 16 GB system RAM. FP16 is the initial CUDA compute format; retain FP32 LoRA master parameters. No assumptions about performance or feasibility until measured on target hardware.

## Scope discipline
No UI work. No ComfyUI integration. No changes to the existing inference repository. Keep experiments small, measurable and independently testable.


## Manual integration workflow
Use `python scripts/validate_real_projection.py` for the real Sulphur projection check. It reports stage progress and a final JSON summary, including RAM/VRAM, dequantization/forward/backward timing, output parity and finite-difference checks for LoRA A/B. Keep the small unittest suite for development, but do not make the user run test discovery as the primary milestone check.
