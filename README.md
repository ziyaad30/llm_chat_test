# Sulphur 2 LoRA Trainer

Independent development project for investigating LoRA training directly through frozen, CPU/mmap-resident GGUF weights.

This repository was repurposed from a small Flask chat application. The chat application is removed on the `trainer-dev` branch. The original `main` branch is preserved.

## Current status

**Prototype scaffold only. Training is not implemented yet.**

The first engineering milestone is a custom quantized linear autograd operation:
- Keep quantized GGUF storage on ordinary CPU memory.
- Materialize only the active projection for its forward operation.
- Discard the temporary unpacked matrix after forward.
- Re-materialize it during backward to calculate input gradients.
- Never calculate gradients for frozen base weights.
- Train LoRA A/B parameters in FP32.
- Verify forward and gradients against a full-precision reference.

The current `trainer/linear.py` provides the generic autograd/LoRA wrapper with an injected dequantization callback. It does **not** yet decode GGUF Q4_K_M blocks itself. A real GGUF decoder and format-specific tests are required before connecting it to Sulphur 2.

## Target environment

- Windows 11
- Python 3.12
- PyTorch CUDA build compatible with the installed NVIDIA driver
- GTX 1650 4 GB VRAM
- 16 GB system RAM
- Sulphur 2 distilled Q4_K_M GGUF, 48 paired video/audio transformer blocks

Do not replace the user's existing PyTorch/CUDA environment or custom llama-cpp-python build as part of this project.

## Asset defaults

- Transformer: `models/diffusion_models/sulphur-2-distilled-Q4_K_M.gguf`
- Gemma: `models/clip/gemma-3-12b-it-Q3_K_S.gguf`
- Connector: `models/clip/ltx-2.3-22b-distilled_embeddings_connectors.safetensors`

Override paths with `SULPHUR_GGUF`, `GEMMA_GGUF`, and `LTX_CONNECTOR`.

## Setup

Install Flask in the existing project environment if needed:

```bash
python -m pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:5000.

Run the CPU reference test:

```bash
python -m unittest discover -s tests -v
```

PyTorch is deliberately not pinned or reinstalled by requirements.txt. Install/retain the CUDA-enabled build already configured on the development machine.

## Design constraints

- Do not dequantize the complete transformer.
- Do not pin the full GGUF in memory.
- Keep base weights frozen; only LoRA parameters are trainable.
- Stream one projection at a time where practical.
- Backward must propagate input gradients through frozen quantized weights.
- Use checkpoint/recompute across transformer blocks; do not retain all block activations.
- Preserve paired video/audio semantics and exact LTX-2.3 conditioning/objective.
- No ComfyUI dependency.
- No copied or ported Xyntetik implementation. External projects are design references only; implement independently.

See [TODO.md](TODO.md) and [dev_notes.md](dev_notes.md) before implementation work.
