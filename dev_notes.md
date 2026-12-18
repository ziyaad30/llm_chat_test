# Developer notes

Read this file and TODO.md before changing code.

## Project boundary
This is a new, independent trainer project. The `lite_video` repository is a read-only architectural/reference comparison, not the trainer codebase. Do not add trainer implementation to that repository.

## External references and provenance
Xyntetik Runner and other projects may be studied to understand algorithms, quantization layouts and training design. Do not copy or port their source code. Derive the required operations and implement them independently.

## Core architecture
The frozen base remains quantized and CPU/mmap-backed. Dequantize only the active projection for forward or backward, then release the temporary matrix. The backward pass needs input gradients through the frozen base weights but must not calculate base-weight gradients.

LoRA A/B parameters and optimizer master state should initially use FP32. Start with ordinary CPU memory; do not pin the complete model. Benchmark transfer strategies before changing this.

## Numerical correctness
Every custom backward operation needs comparison against a full-precision reference and finite-difference checks where applicable. A plausible loss curve is not a substitute for gradient validation.

## Streaming and memory
The target model has 48 paired video/audio transformer blocks. Preserve the streaming design: do not load/dequantize the entire model. Use explicit checkpoint/recompute boundaries and reverse-order block reload during backward. Do not call torch.cuda.empty_cache() after every projection/block; measure and manage memory deliberately.

## Hardware
Target: Windows 11, Python 3.12, PyTorch CUDA, GTX 1650 4 GB VRAM, 16 GB system RAM. FP16 is the initial CUDA compute format; retain FP32 LoRA master parameters. No assumptions about performance or feasibility until measured on the target machine.

## Scope discipline
No chat application, Qwen model, conversation database, image-upload pipeline, or ComfyUI integration belongs in this repository. Do not invent a web UI feature before the underlying trainer operation exists. The Flask page is currently only a local development/status shell.
