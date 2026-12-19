# Sulphur 2 audio architecture notes (reference only)

> **Scope decision:** Audio is not a LoRA training target. These notes are retained to document the paired model architecture and support future frozen-audio conditioning/forward implementation. Do not add audio trainable parameters, audio LoRA adapters, audio optimizer state, or audio training tests.

## Audio self-attention shape

- Hidden width: 2048.
- Attention heads: 32.
- Head dimension: 64.
- Attention projections in the reference architecture: query, key, value, output; an optional per-head gate may also be present.
- Q/K use RMS normalization before rotary position embedding.
- Attention uses scaled dot-product attention.
- Audio position information is based on causal audio patch intervals and 1D split rotary embeddings.
- Audio transformer weights remain frozen during the planned video-only LoRA training.

## Training implications

- Do not allocate audio LoRA A/B matrices.
- Do not include audio parameters in the optimizer or gradient accumulation.
- Do not calculate audio parameter gradients.
- Preserve audio conditioning and the model's paired video/audio forward contract only where required by the video training objective.
- Keep audio architecture code out of the trainable path unless a future, explicit scope change authorizes it.

## Validation boundary

The user ran the temporary audio self-attention diagnostic successfully: dense-reference max absolute error 0.0; all q/k/v/output/gate LoRA A/B factors changed over three optimizer steps; peak RSS 1,363,779,584 bytes; peak CUDA allocation 44,436,480 bytes; elapsed 2.688 seconds. This is recorded only as reference architecture validation. Audio self-attention training code and its runner were removed immediately afterward. Audio remains excluded from LoRA training.
