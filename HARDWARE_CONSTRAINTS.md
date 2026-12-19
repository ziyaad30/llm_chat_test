# Hardware Constraints and Training Design

This document records the target hardware limits for the Sulphur 2 / LTX-2.3 LoRA trainer. Read it before changing the training data pipeline, memory management, model loading, or training loop.

## Target system

- GPU: NVIDIA GeForce GTX 1650
- GPU memory: 4 GB VRAM
- System memory: 16 GB RAM
- Operating system: Windows 11

## Non-negotiable design constraint

Training must use **resized images at a resolution that can be handled reliably by this system**. Do not assume that original, full-resolution dataset images can be loaded onto the GPU.

The training pipeline should:

1. Resize images before they are transferred to the GPU.
2. Make the training resolution configurable; do not hard-code an untested resolution as universally safe.
3. Keep GPU allocations within the GTX 1650's 4 GB VRAM budget, leaving room for CUDA/runtime overhead.
4. Keep CPU memory use within the 16 GB system RAM budget.
5. Avoid loading the full GGUF model into RAM or VRAM. Follow the project's mmap-backed, streamed-weight approach and materialize only the tensors needed for the current operation.
6. Avoid unnecessary copies and retaining batches, decoded weights, or intermediate tensors longer than needed.
7. Establish practical image dimensions through small, measured tests on the target machine before attempting longer training runs.

## Resolution policy

The exact training resolution is **not fixed yet**. It must be selected by testing the actual training path and monitoring peak VRAM and system RAM. Prefer a reliable, repeatable resolution over a larger resolution that causes out-of-memory errors or system instability.

If the pipeline supports aspect-ratio preservation, resize while preserving the image content and use a consistent batch shape where required by the model.

## Developer instruction

These limits are part of the project requirements, not optional optimization suggestions. Do not design or recommend a training implementation that assumes a high-end GPU, more than 4 GB VRAM, or more than 16 GB RAM. Update this document if the user explicitly changes the target hardware or constraints.
