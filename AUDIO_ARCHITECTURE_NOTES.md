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

The trainer's successful hardware milestones currently cover the real GGUF projection and video self-attention only. Audio self-attention is documented as architecture context, not implemented or validated as a training capability.
