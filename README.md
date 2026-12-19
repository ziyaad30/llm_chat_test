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

The integration runner remains available at `scripts/validate_video_self_attention.py`. The user's run used block 0, four video tokens (1 frame × 2 × 2 latent grid), rank 2 and three optimizer steps. Peak RSS was about 1.37 GB and peak CUDA allocation about 120.5 MB. This remains a video self-attention slice, not a complete transformer block.


## Audio training scope

Audio is **not part of the LoRA training scope**. The trainer will optimize video-side LoRA parameters only. Audio remains part of the frozen model's inference/conditioning architecture where required, but no audio attention LoRA parameters, audio optimizer state, or audio training path should be added. The reference audio architecture notes are kept in `AUDIO_ARCHITECTURE_NOTES.md` for future reference only.



## Validated milestone: real video text cross-attention

`trainer/video_cross_attention.py` implements the video-query/text-context attention path from each block's `attn2`: video Q and text K/V projections, Q/K RMS normalization, 32-head scaled dot-product attention, optional per-head gate, and output projection. All adapters are video-side LoRA; text context is an input and remains free of trainable adapter parameters. No RoPE is applied. Query AdaLN, prompt K/V modulation and the gated residual are intentionally left for the following block-prefix milestone.

Run the real-GGUF forward/backward integration check:

```bash
python scripts/validate_video_text_cross_attention.py
```

Defaults use block 0, eight video query tokens, 1024 text-context tokens, rank 2, three optimizer steps and CUDA FP16 when available. The runner compares the zero-LoRA output against a dense reference, checks gradients for video queries and text context, verifies every LoRA factor updates, and reports RAM/VRAM and timings. The user's GTX 1650 run passed with exact dense-reference parity (max absolute error 0.0), finite video/context gradients and nonzero updates to all LoRA A/B factors. Peak RSS was about 1.30 GB and peak CUDA allocation about 179 MiB. This validates the attention slice; the integrated block-prefix test remains pending.

## Integrated video text cross-attention block prefix

`trainer/video_text_cross_attention_block.py` now wraps the attention path with post-attention RMSNorm, query AdaLN (block scale/shift table plus timestep modulation), static prompt K/V modulation, and the timestep-gated residual. The integration runner uses the real GGUF block tables and compares its zero-LoRA output to an independently assembled dense projection reference, then checks backward gradients and LoRA updates:

```bash
python scripts/validate_video_text_cross_attention_block.py
```

The user's GTX 1650 run passed with exact dense-reference parity (max absolute error 0.0), finite video/context gradients and nonzero updates to every q/k/v/output/gate LoRA A/B factor. Peak RSS was 1,292,726,272 bytes and peak CUDA allocation was 196,457,984 bytes. It is still only a video attention prefix, not a complete transformer block; audio attention, AV attention and FFN are not included.

## Inference memory reference

The inference runtime trims its process working set every 7 completed transformer blocks (7, 14, 21, 28, 35, 42 in a full 48-block pass); tested overrides include 3 and 5. The streamed trainer now applies the same default cadence independently during bank initialization and each forward/backward pass. It runs garbage collection plus the Windows process working-set trim API (or best-effort libc heap trim elsewhere), and reports before/after RSS in `working_set_trim` progress events. Configure with `--trim-interval N`. This is process-RAM trimming, not CUDA cache clearing.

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


## Composed video self-attention + text cross-attention prefix

`trainer/video_attention_block_prefix.py` now runs both video attention stages in reference order: self-attention AdaLN + split RoPE + gated residual, followed by text cross-attention query AdaLN + prompt K/V modulation + gated residual. Audio and FFN are intentionally excluded.

Validate both stages together against a dense reference from the real GGUF:

```bash
python scripts/validate_video_attention_block_prefix.py
```

Defaults use block 0, a 2 × 2 × 2 latent grid (8 video tokens), 1024 text tokens, rank 2 and three optimizer steps. The runner checks dense-reference parity, video/context gradients, every self- and cross-attention LoRA factor, RAM/VRAM and timings. The user's GTX 1650 validation passed: exact dense-reference parity (0.0), finite gradients and updates to all self-/cross-attention LoRA factors. Peak RAM was about 1.33 GiB and peak VRAM about 191 MiB.


## Video feed-forward and composed video block

`trainer/video_feed_forward.py` adds the real-GGUF video FFN (`ff.net.0.proj` → tanh-approximate GELU → `ff.net.2`) with video-only LoRA on both projections. `trainer/video_transformer_block.py` composes video self-attention, text cross-attention and the FFN, including FFN AdaLN and gated residual.

Run the complete video-side block validation:

```bash
python scripts/validate_video_transformer_block.py
```

The real-GGUF runner compares against a dense reference, checks video/context gradients, verifies updates to every attention and FFN LoRA A/B factor, and reports RAM/VRAM and per-step timings. GTX 1650 hardware validation is pending. Audio and bidirectional AV attention remain excluded; this is not yet the complete paired video/audio block.


## Activation checkpointing

A non-reentrant activation-checkpoint wrapper is available for the complete video-side block:

```bash
python scripts/validate_video_block_checkpoint.py
```

The real-GGUF test compares ordinary and checkpointed outputs, input gradients and all video LoRA gradients, and confirms that the block is recomputed during backward. This first milestone checkpoints one block while its module object remains resident. The separate streamed runner now reconstructs all 48 video blocks by default; the full-stack hardware run and memory savings at realistic video lengths still need GTX 1650 measurement.


## Streamed multi-block checkpoint prototype

The single-block checkpoint parity test passed on the GTX 1650. The next implementation milestone adds `trainer/video_streaming.py`: persistent FP32 LoRA master parameters and optimizer state remain on CPU, while each block object is reconstructed for its checkpointed forward and reconstructed again during backward. The GGUF mmap owner is retained by the projection autograd context until its backward work is complete. This avoids keeping all block module objects resident, while preserving gradients to the same persistent LoRA Parameters.

Run the full 48-block video stack by default (two optimizer steps, checkpointed backward reload, CPU FP32 LoRA masters, per-block initialization and reload `block_progress` events, input/LoRA gradients, and RAM/VRAM/timing):

```cmd
git pull
python scripts/validate_video_multi_block_streaming.py
```

To isolate a smaller slice while debugging, pass `--blocks 0 1`. The default uses a deliberately tiny latent geometry to validate the complete 48-block reload schedule; realistic-sequence memory behavior remains a separate benchmark.

## Streamed progress display

Block reload progress is measured independently for each pass. Forward and backward recomputation each display 0–100%; the separate `reload_calls_total` field tracks cumulative reconstruction work across both optimizer steps. The expected full 48-block test therefore shows four passes, rather than one counter reaching 400%.


## Validated milestone: all-48-block streamed checkpoint training

The user's GTX 1650 run of `python scripts/validate_video_multi_block_streaming.py` passed on the real Sulphur 2 distilled Q4_K_M GGUF with all 48 video blocks. Two forward/backward training steps completed with exactly 192 block reconstructions, finite input gradients, finite/nonzero second-step gradients and optimizer updates to all 1,152 LoRA Parameter tensors (11,016,192 trainable scalar parameters). FP32 LoRA masters remained on CPU. Peak CUDA allocation was 506,257,408 bytes (~483 MiB), final RSS was 2,122,784,768 bytes, and 30 working-set trims ran at the configured seven-block cadence. The test used only 8 video tokens (2 × 2 × 2 latent geometry); realistic sequence-length memory and runtime are still unvalidated. This validates the streamed video training mechanism, not yet the LTX diffusion objective or an end-to-end dataset-to-adapter training run.


## Still-image training target and quick smoke test

The intended LoRA dataset consists of **still images**, not long video clips. The 48-block video-side transformer stack is the trainable token path; the image VAE latent, patchification, positional geometry and diffusion objective still need to be matched exactly before this can be called image training. Audio LoRA remains excluded.

For a short sanity check of the single-frame transformer path, run only block 0 with a tiny one-token latent geometry:

```cmd
git pull
python scripts/validate_single_frame_one_block.py
```

This runner performs one forward, one checkpoint-recomputed backward and one optimizer update against the real GGUF block weights. Its input hidden states and timestep modulation are synthetic: it validates neither image encoding nor the LTX image-training objective. It should be much shorter than the all-48-block test.


## Still-image latent packing and real patchifier

The single-image latent contract is `[1,128,1,H/32,W/32]`. The trainer validates and packs it into `[1,H_latent*W_latent,128]`, builds one-frame video positional bounds, then applies the frozen real-GGUF `patchify_proj` projection (`[4096,128]` plus bias) one tensor at a time. The helper keeps the VAE outside the training engine; cached latents are expected as ordinary CPU FP32 tensors.

Run the short real-GGUF input-boundary check:

```cmd
git pull
python scripts/validate_single_image_patchify.py
```

The default synthetic latent isolates packing and the real patchifier. To validate an actual cached image-VAE tensor, pass `--latent PATH.pt --height H --width W` (dimensions must be multiples of 32). Neither mode tests the diffusion noise/velocity objective yet.


## Still-image flow-matching objective

The still-image objective now follows the LTX standard video-training flow-matching contract: mix clean image tokens and Gaussian noise linearly using a per-sample sigma, train the transformer to predict velocity `noise - clean`, map sigma to timestep with `round(sigma * 1000)`, and use full-image mean-squared error. There is no first-frame conditioning mask for an unconditioned still-image sample. Loss accumulates in FP32.

Run the short objective algebra/gradient check:

```cmd
git pull
python scripts/validate_image_flow_matching_objective.py
```

The runner uses synthetic tensors and does not yet validate the configured timestep-sampler distribution or integrate the objective with the streamed 48-block transformer.


## Still-image timestep sampling

The image objective now has the LTX-2 trainer's default `shifted_logit_normal` sigma sampler, plus its `uniform` alternative. The shifted sampler uses `std=1.0`, `eps=0.001`, `uniform_prob=0.1`, and the official linear sequence-length shift (0.95 at 1024 tokens, 2.05 at 4096). The actual image token count is used as the sequence length, including below 1024 tokens. Parameters and mode remain configurable through `create_timestep_sampler(mode, **params)`.

Validate the sampler on CUDA or CPU:

```cmd
git pull
python scripts/validate_image_timestep_sampler.py
```

This checks distribution bounds and sequence-length handling; it does not yet integrate the sampler with a complete transformer training step.


## Integrated still-image training-step prototype

The first end-to-end *transformer-side* image training-step API is now in place. It combines the sampled flow-matching noise/velocity target, real GGUF patchifier, streamed video-only LoRA blocks, frozen GGUF output head and FP32 loss with an optimizer update. Audio is not loaded or trained.

Run the short real-GGUF check:

```cmd
git pull
python scripts/validate_image_training_step.py
```

It defaults to block 0 and a 1-token latent geometry and performs two optimizer steps. You can pass `--latent PATH.pt` for a real cached image latent and `--text-context PATH.pt` for an already-projected `[1,K,4096]` text context. The current runner intentionally uses zero timestep modulation and synthetic text context unless a context file is supplied. Therefore it validates real GGUF transformer/output/loss/LoRA optimizer integration, **not yet** the actual checkpoint AdaLN timestep embedder or Gemma/connector/caption-projection path. Those are the immediate next tasks after this hardware check.


## Real video AdaLN timestep conditioning

`trainer/adaln_timestep.py` now computes the checkpoint's frozen video `adaln_single` block modulation and distinct output timestep embedding from the sampled sigma, using the GGUF timestep scale multiplier. Validate the real GGUF tensors and both output paths against the inference-formula reference on the GTX 1650:

```cmd
git pull
python scripts/validate_real_adaln_timestep.py
```

This focused test does not yet wire AdaLN into the training-step API. After it passes, the next implementation is to replace the synthetic zero modulation in `validate_image_training_step.py` with the real outputs and revalidate the optimizer step. Gemma/connector integration comes after that.
