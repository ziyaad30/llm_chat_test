# TODO

## Phase 0 — repository conversion
- [x] Create isolated `trainer-dev` branch.
- [x] Remove the Flask chat application and its conversation/image-upload frontend.
- [x] Establish trainer project documentation and a minimal status UI.
- [x] Add a generic frozen-linear + LoRA autograd prototype.
- [x] Run generic autograd tests against a synthetic CPU dequantizer (development runtime).
- [ ] Run tests in the user's Windows CUDA environment.

## Phase 1 — prove quantized linear backward
- [ ] Implement/read GGUF tensor metadata and quantization block layouts.
- [ ] Implement Q4_K_M constituent tensor decoding without full-model dequantization.
- [ ] Validate exact GGUF shape/orientation, offsets, strides and block alignment.
- [ ] Add real Q4_K_M forward and input-gradient operations.
- [ ] Compare outputs and gradients against FP32 reference calculations.
- [ ] Add finite-difference checks for LoRA A/B gradients.
- [ ] Measure peak VRAM, system RAM and transfer/dequantization time over repeated steps.
- [ ] Verify no temporary projection weights survive between calls.

## Phase 2 — training memory strategy
- [ ] Define activation checkpoint boundaries and reverse-order block reload.
- [ ] Implement recomputation without retaining full attention maps.
- [ ] Measure activation and gradient memory for realistic sequence buckets.
- [ ] Select optimizer/state placement based on measurements; do not assume bitsandbytes is required.

## Phase 3 — Sulphur 2 block backward
- [ ] Implement and validate video self-attention backward.
- [ ] Implement and validate audio self-attention backward.
- [ ] Implement text cross-attention backward.
- [ ] Implement both directions of bidirectional AV attention.
- [ ] Implement normalization, RoPE, AdaLN, gates, residuals and FFN backward.
- [ ] Verify one complete paired video/audio block against a reference.

## Phase 4 — diffusion training
- [ ] Specify the exact LTX-2.3/Sulphur 2 noise/velocity objective and scheduler behavior.
- [ ] Define dataset, latent, audio and cached Gemma embedding contracts.
- [ ] Implement a minimal training step and gradient accumulation.
- [ ] Demonstrate finite loss and repeatable LoRA updates.
- [ ] Save adapter in the format consumed by the existing inference runtime.
- [ ] Verify trained adapter with the independent inference implementation.

## Hardware constraints
- [ ] GTX 1650 4 GB VRAM; FP16 CUDA compute initially, FP32 LoRA master parameters.
- [ ] 16 GB system RAM; ordinary CPU memory by default, no full-model pinning.
- [ ] Never claim the complete trainer fits or is performant until measured.
