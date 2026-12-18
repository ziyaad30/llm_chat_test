# Developer notes

Read this file and TODO.md before changing code.

## Project boundary
This is an independent Python/CUDA training-engine project. The `lite_video` repository is a read-only architectural/reference comparison, not the trainer codebase. Do not add trainer implementation to that repository.

## No web application
No Flask, Gradio, web server, browser UI, chat backend, conversation database or image-upload application. This repository is for the training engine, numerical tests, command-line experiments and supporting documentation only.

## External references and provenance
Xyntetik Runner and other projects may be studied to understand algorithms, quantization layouts and training design. Do not copy or port their source code. Derive required operations and implement them independently.

## Core architecture
The frozen base remains quantized and CPU/mmap-backed. Dequantize only the active projection for forward or backward, then release the temporary matrix. Backward must propagate input gradients through frozen base weights but must not calculate base-weight gradients.

LoRA A/B parameters and optimizer master state should initially use FP32. Start with ordinary CPU memory; do not pin the complete model. Benchmark transfer strategies before changing this.

## Numerical correctness
Every custom backward operation needs comparison against a full-precision reference and finite-difference checks where applicable. A plausible loss curve is not a substitute for gradient validation.

## Streaming and memory
The target model has 48 paired video/audio transformer blocks. Preserve streaming: do not load or dequantize the entire model. Use explicit checkpoint/recompute boundaries and reverse-order block reload during backward. Do not call torch.cuda.empty_cache() after every projection/block; measure and manage memory deliberately.

## Hardware
Target: Windows 11, Python 3.12, existing CUDA-enabled PyTorch, GTX 1650 4 GB VRAM, 16 GB system RAM. FP16 is the initial CUDA compute format; retain FP32 LoRA master parameters. No assumptions about performance or feasibility until measured on target hardware.

## Scope discipline
No UI work. No ComfyUI integration. No changes to the existing inference repository. Keep experiments small, measurable and independently testable.
