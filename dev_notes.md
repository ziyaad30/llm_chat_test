# Developer notes

Read this file and TODO.md before changing code.

## Project boundary
This is an independent Python/CUDA training-engine project. The `lite_video` repository is a read-only architectural/reference comparison, not the trainer codebase. Do not add trainer implementation to that repository.

## Desktop GUI scope
A lightweight native Tkinter desktop front end (`beta_train_gui.py`) is an approved exception to the original CLI-only scope. It must launch `scripts/train_image_dataset.py` as a subprocess and must not duplicate training logic. Keep the interface local/native; do not add Flask, Gradio, a web server, browser UI, chat backend or image-upload application.

The GUI exposes a user-selected total target epoch count, the exact checkpoint file used for resume, and an adapter filename/prefix. The adapter value is passed through to the trainer's existing numbered snapshot logic; for example `feet_lora.safetensors` yields `feet_lora_001.safetensors`, `feet_lora_002.safetensors`, and so on. When resuming, `--epochs` is the final target epoch, not a count of additional epochs.

The stdout reader runs on a daemon thread and communicates through a queue. Tk processes a bounded batch of events per timer tick so sustained block-progress output cannot monopolize the GUI event loop.

The GUI consumes newline-delimited JSON progress events. Keep fine-grained LoRA-bank initialization, forward/backward block reload, sample, optimizer-update, checkpoint and RAM/VRAM events machine-readable. Do not make GUI progress look more granular than the trainer events actually support.

## No web application
No Flask, Gradio, web server, browser UI, chat backend, conversation database or image-upload application. This repository is for the training engine, numerical tests, command-line experiments, a native desktop front end and supporting documentation only.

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


## Windows script path handling
Every standalone script under `scripts/` must resolve the repository root from `Path(__file__).resolve().parents[1]` and insert it into `sys.path` before importing the local `trainer` package. This is required because Windows launches scripts with the `scripts` directory—not necessarily the repository root—as the first import path, especially when invoked by absolute path from Desktop or another working directory. Resolve model paths from the repository root or an explicitly documented absolute override; never assume the current working directory is the repository.

## Manual integration workflow
Use `python scripts/validate_real_projection.py` for the real Sulphur projection check. It reports stage progress and a final JSON summary, including RAM/VRAM, dequantization/forward/backward timing, output parity and finite-difference checks for LoRA A/B. Keep the small unittest suite for development, but do not make the user run test discovery as the primary milestone check.

## Autonomous milestone progression — important
When the user posts a successful test result (for example, JSON with `"status":"ok"`), treat that milestone as accepted and immediately continue to the next concrete implementation milestone. **Do not ask whether to run the next test, do not ask for confirmation to continue, and do not wait for the user to say "next".** The user's result is the signal to proceed.

For each successful milestone:
1. Interpret the result, identify what it proves and what remains unverified.
2. Inspect the current trainer code, this file, `TODO.md`, and the read-only `lite_video` reference where relevant before changing core implementation.
3. Implement the next logical piece of the training engine; do not substitute another trivial/unit-test-only milestone when a real integration step is possible.
4. Add or adapt one concise, meaningful integration runner that exercises the new capability on the real Sulphur GGUF and reports progress plus machine-readable JSON, including RAM/VRAM and timings where relevant.
5. Update `TODO.md` and these notes to reflect actual implementation and validation status. Never mark a hardware test as passed until the user supplies its result.
6. Commit and push changes to `trainer-dev` when repository access permits, then give the user the exact pull/run command and explain what the result will validate.

Pause for user input only when a genuinely blocking missing requirement, destructive choice, or materially ambiguous design decision cannot be resolved from the repository and reference implementation. Routine next steps and test sequencing are not confirmation gates. Keep progressing from projection validation to attention, paired transformer-block forward/backward, streamed multi-block recomputation, and ultimately the full training step.

## Video self-attention implementation status
`trainer/video_attention.py` now provides a real-GGUF video self-attention module for one Sulphur block: q/k/v and output LoRA projections, optional gate projection, frozen checkpoint Q/K RMS weights, latent-grid split RoPE, and PyTorch scaled-dot-product attention. `scripts/validate_video_self_attention.py` compares its zero-LoRA output to a dense reference assembled from the same real GGUF tensors, then runs repeated backward/Adam steps and reports memory/timing.

The user supplied a successful GTX 1650 run for this slice; see the hardware result below. The next video-only component is text cross-attention. Audio is excluded from training.


## Video self-attention hardware result

The user supplied a successful GTX 1650 result for `scripts/validate_video_self_attention.py`: exact dense-reference parity (max absolute error 0.0), finite gradients and nonzero updates for q/k/v/output/gate LoRA A/B factors over three Adam steps. Peak RSS was 1,367,998,464 bytes and peak CUDA allocation was 120,548,352 bytes. This validates only the tested four-token video self-attention slice.

## Inference working-set trim reference

The existing inference runtime's default process working-set trim interval is 7 completed transformer blocks: after blocks 7, 14, 21, 28, 35 and 42 in a full 48-block pass. Overrides of 3 and 5 were also exercised. See `INFERENCE_MEMORY_NOTES.md`. The trainer now independently applies the same 7-block cadence to its own completed block constructions/executions; see the streamed trainer section below. Do not add per-projection CUDA cache clearing.

## Real still-image training-step hardware result

The user supplied a successful GTX 1650 run of `scripts/validate_image_training_step.py` using the real cached LTX-2.3 image latent `[1,128,1,8,8]` and cached projected video text context `[1,1024,4096]`. Two optimizer steps completed with finite losses/gradients; all 24/24 LoRA parameter tensors updated across 229,504 trainable parameters. The test used 64 image tokens and real GGUF `adaln_single` timestep conditioning. Peak CUDA allocation was 513,474,560 bytes, reserved VRAM 652,214,272 bytes, RSS 1,364,152,320 bytes, elapsed 21.4587 seconds. This validates the cached-context training-step path; it does not establish that Gemma capture and the eight-block connector have been run in the same process as training.

## Audio is inference-only for this trainer

Do not implement or train audio LoRA parameters. The training target is video-side LoRA only. Keep audio transformer details as reference documentation in `AUDIO_ARCHITECTURE_NOTES.md`; audio weights stay frozen and any required audio processing exists only to preserve the model's conditioning/forward contract. Do not add audio optimizer state, audio-specific trainable modules, or audio training integration tests. Continue with the video training path and only include frozen audio operations when a paired-block dependency requires them.


## Audio architecture validation (reference only)

The user supplied a successful run of the temporary audio self-attention diagnostic: exact dense-reference parity, all LoRA A/B factors updated in three optimizer steps, peak RSS 1,363,779,584 bytes, peak CUDA allocation 44,436,480 bytes, elapsed 2.688 seconds. This is recorded only as architecture/numerical reference. Audio LoRA code and its training runner were removed; audio remains outside training scope.

## Video text cross-attention implementation

`trainer/video_cross_attention.py` and `scripts/validate_video_text_cross_attention.py` implement the next video-only milestone. The module uses block `attn2` q from video hidden states, k/v from text context, checkpoint Q/K RMS weights, 32 × 128 SDPA, optional scalar-per-head gate, and no RoPE. Caller-supplied query modulation and prompt K/V modulation, plus the gated residual, remain for subsequent block-prefix integration. The runner compares against a dense reference, checks gradients through video and context inputs, checks all LoRA factors and emits memory/timing JSON. The user supplied a successful GTX 1650 run: exact dense-reference parity (max absolute error 0.0), finite gradients and nonzero updates for all q/k/v/output/gate LoRA factors over three Adam steps. Peak RSS was 1,297,788,928 bytes and peak CUDA allocation was 187,708,416 bytes. This validates the attention slice only; the integrated block prefix is the next hardware check.

## Video text cross-attention block prefix

`trainer/video_text_cross_attention_block.py` adds post-attention RMSNorm, query AdaLN from the block scale/shift table plus timestep modulation, static prompt K/V modulation, video text cross-attention and the timestep-gated residual. LoRA remains limited to video-side attention projections. `scripts/validate_video_text_cross_attention_block.py` compares the integrated zero-LoRA output against a dense real-GGUF reference, then checks video/context gradients and LoRA updates. The user supplied a successful GTX 1650 run: exact dense-reference parity (max absolute error 0.0), finite video/context gradients and nonzero updates to all q/k/v/output/gate LoRA factors over three Adam steps. Peak RSS was 1,292,726,272 bytes and peak CUDA allocation was 196,457,984 bytes. This validates the complete video text cross-attention prefix, but not the preceding self-attention stage or a full transformer block.


## Composed video self-attention + text cross-attention prefix

`trainer/video_attention_block_prefix.py` now composes the block's video self-attention and text cross-attention in reference order. It includes self-attention AdaLN, split RoPE, gated residual, then post-self-attention RMSNorm, text-query AdaLN, static prompt K/V modulation, cross-attention and its gated residual. Only video attention projections have LoRA factors. Audio operations and FFN remain omitted.

`scripts/validate_video_attention_block_prefix.py` builds a dense real-GGUF reference for both attention stages, checks output parity, finite gradients through video and text context, and updates across all self- and cross-attention LoRA factors. The user supplied a successful GTX 1650 run: exact dense-reference parity (max absolute error 0.0), finite video/context gradients, and nonzero updates to every self- and cross-attention LoRA factor over three Adam steps. Peak RSS was 1,426,726,912 bytes and peak CUDA allocation was 200,033,280 bytes. The user supplied a successful GTX 1650 run for the complete video-side block: exact dense-reference parity (0.0), finite video/context gradients and nonzero updates for all 24 LoRA A/B factors across self-attention, text cross-attention and FFN. Peak RSS was 1,581,182,976 bytes and peak CUDA allocation was 496,134,144 bytes. This validates one block only; multi-block memory scheduling remains unvalidated.


## Video FFN implementation

`trainer/video_feed_forward.py` implements the video FFN using the real GGUF projections `ff.net.0.proj` and `ff.net.2`, tanh-approximate GELU, frozen base weights and video-only LoRA. `trainer/video_transformer_block.py` composes the self-attention prefix, text cross-attention prefix and FFN in the reference order. The FFN uses the video block table/timestep slice 3:6 for RMSNorm AdaLN shift/scale and gated residual. Audio remains excluded from training.

`scripts/validate_video_transformer_block.py` compares the complete video-side block against a dense real-GGUF reference and validates input gradients plus every attention and FFN LoRA factor over optimizer steps. Hardware validation is pending. This is the video stream of a paired block; audio and bidirectional AV attention are not trainable or included.


## Complete video-side block hardware validation

The user supplied a successful run of `scripts/validate_video_transformer_block.py` on the GTX 1650. It achieved exact dense-reference parity (max abs error 0.0), completed three optimizer steps and updated all 24 LoRA A/B factors across self-attention, text cross-attention and both FFN projections. Peak RSS: 1,581,182,976 bytes; peak CUDA allocation: 496,134,144 bytes. Audio remained excluded/frozen. This validates one complete video-side block, not the paired AV block or a multi-block training pass.

## Activation checkpointing milestone

`trainer/video_checkpoint.py` wraps a video block in PyTorch non-reentrant activation checkpointing. The wrapper recomputes block internals during backward while the existing GGUF linear autograd path continues to materialize one frozen projection at a time. `scripts/validate_video_block_checkpoint.py` compares ordinary and checkpointed forward outputs, input gradients and every LoRA parameter gradient on the real GGUF, and verifies that recomputation occurred. This is a single-block activation-recompute proof only. It does not yet evict/reconstruct block objects, schedule reverse-order loading across 48 blocks, or prove sequence-length memory savings. Those remain the next milestones.


## Streamed video-block reload prototype

`trainer/video_streaming.py` introduces persistent FP32 CPU LoRA master parameters for a selected set of video blocks. Each checkpoint invocation constructs a fresh `GGUFVideoTransformerBlock`, injects the same persistent LoRA Parameters, executes it, and closes the block object. Non-reentrant checkpointing invokes the closure again during backward, naturally rebuilding blocks in reverse autograd order. The frozen projection autograd context now retains its GGUF reader owner until backward completes, so mmap-backed quantized views remain valid after the transient module closes. LoRA factors are transferred differentiably to the active input device while their master Parameters and AdamW state remain on CPU.

`scripts/validate_video_multi_block_streaming.py` first served as the selected two-block hardware check, which the user passed. It now defaults to all 48 video blocks and emits a `block_progress` JSON event for every reconstruction, including backward recomputation. It checks input gradients and uses two optimizer steps so initially-zero-B LoRA factors can receive nonzero gradients and update. Full-stack hardware validation and realistic-sequence memory measurements remain pending.

## All-48-block streamed validation runner

The multi-block integration runner now defaults to all 48 video block IDs rather than the earlier two-block smoke test. Each checkpoint invocation emits a `block_progress` JSON event identifying the block and reload count, including recomputation during backward. The test retains the small 8-token latent geometry by default so the first full-stack check isolates block reconstruction, reverse-order recomputation, and persistent CPU LoRA gradient/update behavior. Override the block list with `--blocks 0 1` for a focused two-block diagnostic. Passing this full-stack test will not by itself establish realistic-sequence memory feasibility; longer latent geometry and memory-bucket measurements remain separate work.


## Trainer working-set trimming

The streamed video LoRA bank now defaults to `trim_interval=7`. After every seven completed block constructions during CPU LoRA-bank initialization, and after every seven completed block executions during each streamed forward or checkpoint-recomputed backward pass, it runs Python garbage collection and asks Windows `EmptyWorkingSet` to trim the process working set. On non-Windows systems it makes a best-effort `malloc_trim(0)` call. It does not call `torch.cuda.empty_cache()` and does not pin memory. The integration runner emits `working_set_trim` JSON events with RSS before/after and includes the interval/event count in its final result. Override with `--trim-interval N`; default is 7. The cadence resets between initialization, forward and backward passes so the trim happens after each group of seven completed blocks.


## Streamed progress accounting

The multi-block runner reports each checkpoint reload with a phase-local `completed/total` counter and a 0–100% percentage. Each forward pass resets its own counter; the runner explicitly starts a fresh backward-recompute counter before each `loss.backward()`. The cumulative `reload_calls_total` remains available for diagnostics, but is never used to calculate the phase percentage. With 48 blocks and two optimizer steps, the expected sequence is four separate 0–100% passes (forward, backward, forward, backward), not one percentage rising to 400%.


## All-48-block streamed checkpoint hardware result — 2026-12-19

The user supplied a successful GTX 1650 run of `scripts/validate_video_multi_block_streaming.py` using the real Sulphur 2 distilled Q4_K_M GGUF and all 48 video blocks. The runner completed two training steps: 48 forward reloads + 48 backward recomputations per step, for 192/192 total reloads. All 11,016,192 LoRA trainable scalar parameters were resident as CPU FP32 masters; all 1,152 LoRA Parameter tensors received finite, nonzero second-step gradients and changed after optimizer updates. Input gradients were finite. Peak CUDA allocation was 506,257,408 bytes (~483 MiB); final process RSS was 2,122,784,768 bytes; the 7-block working-set trim ran 30 times (6 bank initialization trims plus 24 across four streamed passes). Forward time was 176.5047 s, backward time 299.1983 s as reported by the runner, total elapsed time 993.6777 s. This proves the complete 48-block video-only streamed checkpoint/recompute and optimizer-update path at the deliberately tiny 8-token geometry. It does not prove realistic video sequence lengths, diffusion loss/objective correctness, dataset handling, adapter serialization, or end-to-end training.


## Still-image LoRA training target

The intended training data is individual still images, not long video clips. The video-side transformer implementation is being reused as the token-processing path, but this does not make a one-frame synthetic hidden-state test equivalent to image training. Before a real image training step, establish the exact LTX-2.3/Sulphur 2 image VAE latent shape, patchifier ordering, positional bounds, timestep/noise target and cached text-conditioning contract. Audio LoRA remains explicitly out of scope.

## Fast single-frame smoke test

`scripts/validate_single_frame_one_block.py` exercises block 0 only, with one frame and a default 1×1 latent-token grid, one short text context, one forward, one checkpoint-recomputed backward and one optimizer update. It uses synthetic hidden states/modulation and the real GGUF block weights. This is intentionally a short transformer/geometry smoke test; it does not encode an image, validate VAE latents, or prove the diffusion objective. Every new standalone script must retain the repository-root `sys.path` bootstrap before importing `trainer`.


## Still-image latent and patchifier contract

The read-only standalone inference reference establishes the single-image VAE output as channel-first `[1,128,1,H/32,W/32]`, with spatial dimensions divisible by 32. Its image preprocessing converts to RGB, scales pixels to `[0,1]`, then the VAE path maps them to `[-1,1]` before encoding; the encoder is returned to CPU after encoding. The reference image encoder returns a CPU FP32 latent. For the trainer, cached latents should therefore be stored as ordinary CPU FP32 tensors and revalidated before use; do not load or keep the VAE resident during transformer training.

The reference transformer input ordering is `latent.permute(0,2,3,4,1).reshape(B,T,128)`, giving `H_latent * W_latent` video tokens for one still image. The frozen GGUF `patchify_proj.weight` is `[4096,128]` (BF16 in the audited Sulphur checkpoint) and its bias is `[4096]` (F32). One-frame positional bounds use the same video grid builder with scale factors `(8,32,32)` and the configured FPS. No audio tensors or audio adapters are part of this image path.

`trainer/video_input.py` implements strict cached-latent validation, token packing, one-frame position bounds and one-at-a-time frozen GGUF patchifier projection. `scripts/validate_single_image_patchify.py` checks the real GGUF projection and reports RAM/VRAM/timing. Its default synthetic latent mode does not claim VAE parity; pass `--latent PATH.pt` to validate a cached tensor from the real image VAE. The image VAE itself is intentionally not imported into this trainer repository.


## Still-image flow-matching objective

The official LTX trainer's standard video strategy samples one sigma per sample, creates the noisy latent as `(1-sigma)*clean + sigma*noise`, predicts velocity with target `noise-clean`, maps sigma to the model timestep using `round(sigma*1000)`, and computes full-token MSE (excluding only explicitly conditioned tokens). A still-image generation sample has no first-frame conditioning token: every image token is generated and contributes to the loss. This matches the inference-side velocity convention `x0 = x_sigma - sigma*velocity`.

`trainer/video_diffusion_objective.py` now implements this image-only batch construction, FP32 loss accumulation, and clean-latent reconstruction helper. Sigma is deliberately an input supplied by a configured timestep sampler; the sampler distribution is not silently hardcoded. The short runner `scripts/validate_image_flow_matching_objective.py` checks the algebra, timestep scaling, finite loss and nonzero prediction gradient using synthetic data. It does not yet run the 48-block transformer or prove the correct sampler configuration for this distilled checkpoint.


## Still-image LTX timestep sampler

The official LTX-2 trainer configuration reference sets `shifted_logit_normal` as the default timestep-sampling mode (with an empty parameter map); its sampler implementation defaults to `std=1.0`, `eps=1e-3`, and `uniform_prob=0.1`. The sequence shift is linearly interpolated from 0.95 at 1024 tokens to 2.05 at 4096 tokens, without clamping the interpolation outside that interval. The trainer implements this algorithm plus the official `uniform` alternative in `trainer/timestep_samplers.py`. The still-image token count is passed directly as sequence length, so image resolution changes the shift. This is based on the current public LTX-2 trainer defaults; the distilled Sulphur checkpoint does not provide a separate sampler override in this repository.

Run `python scripts/validate_image_timestep_sampler.py` to check finite [0,1] outputs, sample_for shape, and shifts at 64, 1024 and 4096 tokens. This is a sampler test only; no transformer training occurs.


## First integrated still-image training step

`trainer/video_output_head.py` loads only the frozen GGUF global `scale_shift_table` and `proj_out` tensors and implements the final LayerNorm/AdaLN/output projection to 128-channel velocity tokens. `trainer/image_training_step.py` composes cached single-image latents, the shifted-logit-normal sampler, flow-matching noise/target construction, real frozen patchifier projection, real GGUF AdaLN timestep conditioning, the streamed video-only LoRA block bank, the frozen output head, FP32 MSE and an optimizer update. It accepts already-projected text context `[1,K,4096]`; AdaLN modulation and output embedding are computed internally from the exact sampled sigma. Audio is absent.
`scripts/validate_image_training_step.py` is the real-GGUF integration runner. It runs two optimizer steps so zero-initialized LoRA B factors can begin training and A factors can receive gradients on the second step. Optional `--latent` accepts a real cached CPU FP32 VAE latent, and optional `--text-context` accepts an already-projected frozen context tensor. The default runner uses a tiny synthetic two-token latent and synthetic text context, but now exercises real GGUF AdaLN. The user hardware-validated this path on 2026-12-19; see the later hardware-pass entry. Gemma connector/caption projection remains unintegrated. The user supplied a successful GTX 1650 baseline run on 2026-12-19: two optimizer steps completed with finite losses and gradients, all 24/24 LoRA parameter tensors changed after optimizer updates, peak CUDA allocation was 425,468,416 bytes, VRAM reserved was 532,676,608 bytes, and process RSS was 1,260,686,336 bytes. The test used block 0, a synthetic two-token latent, synthetic text context `[1,16,4096]`, and synthetic zero timestep modulation. This validates the earlier synthetic-conditioning path only; it is not evidence that the current real-AdaLN integration works.


## Image training runner model-path resolution

`scripts/validate_image_training_step.py` follows the same model lookup as the other real-GGUF integration runners: use the repository-local `models/diffusion_models/sulphur-2-distilled-Q4_K_M.gguf` when present, otherwise fall back to the established local inference asset at `C:\\Users\\User\\PycharmProjects\\pythonProject\\models\\diffusion_models\\sulphur-2-distilled-Q4_K_M.gguf`. An explicit `--gguf PATH` overrides both. Fail immediately with the resolved path if neither exists; never assume the GGUF is checked into this trainer repository.


## Still-image training runner: non-degenerate smoke geometry

The first GTX 1650 run of `scripts/validate_image_training_step.py` reached forward/backward twice but failed its strict update assertion at 21/24 LoRA tensors. The runner's default synthetic latent was `[1,128,1,1,1]` (one video token). For one-token self-attention, the softmax is identically one, so query/key projections have no meaningful attention gradient. The runner now defaults to `[1,128,1,1,2]` (two spatial tokens) so self-attention has a non-degenerate distribution. This is a test-geometry correction, not a relaxation of the all-LoRA-update assertion. Hardware validation remains pending until the user runs the updated script.
## Real AdaLN timestep conditioning — implementation and next run

The inference reference is `lite_video/engine/runtime/adaln_timestep.py` (read-only). Its video path uses a 256-channel sinusoidal embedding with cosine then sine, `timestep_scale_multiplier` from GGUF config (default 1000), and `adaln_single` tensors:
- `adaln_single.emb.timestep_embedder.linear_1.{weight,bias}`
- `adaln_single.emb.timestep_embedder.linear_2.{weight,bias}`
- `adaln_single.linear.{weight,bias}`

For block modulation, the inference calculation is `sinusoidal(t) -> linear_1 -> SiLU -> linear_2 -> SiLU -> linear`, reshaped to `[1,1,9,4096]`. The final output-head embedding is a distinct path: `sinusoidal(t) -> linear_1 -> SiLU -> linear_2`, with no second SiLU, shaped `[1,1,4096]`. Both use `t = sigma * timestep_scale_multiplier`.

Implemented independently in `trainer/adaln_timestep.py`. The focused real-GGUF runner `scripts/validate_real_adaln_timestep.py` compares both outputs against a separate inference-formula reference, checks finite values and exact expected shapes, and reports RAM/VRAM and elapsed time. The user supplied a successful GTX 1650 result on 2026-12-19: exact parity against the independent reference (both max absolute errors 0.0), finite outputs, timestep 500 for sigma 0.5, peak CUDA allocation 311,795,712 bytes, reserved 358,612,992 bytes, RSS 966,701,056 bytes, elapsed 2.8552 seconds.

`run_still_image_training_step` now samples sigma first, computes real block modulation and output embedding from `adaln_single` using that exact sigma, and passes those outputs into the streamed transformer and output head. The duplicate linear_1/linear_2 evaluation was removed: the linear_2 result is reused as the output-head embedding, while a separate SiLU is applied before the 9-way block projection. The validation runner no longer supplies synthetic zero modulation and reports `real_gguf_adaln_single` plus an `adaln_complete` progress event.

**Next command after pulling `trainer-dev`:** `python scripts/validate_image_training_step.py`. The first integrated run failed with `Inference tensors cannot be saved for backward`. Root cause: `compute_video_adaln` is decorated with `@torch.inference_mode()`, so its modulation and output-embedding tensors were inference tensors, but the training step passed them into checkpointed transformer/output-head operations tracked by autograd. Fixed in `trainer/image_training_step.py` by cloning both outputs inside `torch.inference_mode(False)` immediately after the inference-only helper returns; an explicit `torch.is_inference` guard now fails early if either remains an inference tensor. This preserves inference-only GGUF AdaLN computation while making its outputs safe for backward. The integrated real-AdaLN hardware rerun subsequently passed on 2026-12-19; see the dedicated hardware-pass entry below. Real cached VAE latents and Gemma/connector/caption projection remain separate pending milestones.


## Future training loss display requirement

When the actual dataset/training loop is implemented, it must display training loss live in the console like a conventional trainer: show the current step and current loss as training progresses, plus a rolling/averaged loss to make the trend readable. Record loss history to a log/CSV for later inspection. Keep this as CLI progress reporting; this engine repository must remain free of Flask, Gradio or browser UI. Do not add a decorative loss display to the current one-step validation runner unless needed for its diagnostics.


## AdaLN tensor-name lookup correction — 2026-12-19

The first user hardware run of `scripts/validate_real_adaln_timestep.py` stopped before computation with `missing_adaln_tensor:adaln_single.emb.timestep_embedder.linear.weight`. Inspection against the read-only inference implementation identified a trainer helper bug: the shared linear loader was incorrectly placing the final projection under `emb.timestep_embedder`. The checkpoint and inference reference name that final projection `adaln_single.linear.weight` / `adaln_single.linear.bias`; only `linear_1` and `linear_2` belong under `adaln_single.emb.timestep_embedder`. Corrected `trainer/adaln_timestep.py` accordingly. The focused AdaLN hardware validation remains pending; do not proceed to wiring AdaLN into the training step or Gemma conditioning until it passes.

**Next command after pulling the trainer branch:** `python scripts/validate_real_adaln_timestep.py`.


## Inference-mode tensor boundary fix — 2026-12-19

The first hardware run after real AdaLN integration failed during autograd with PyTorch's `Inference tensors cannot be saved for backward` error. The error was traced to `compute_video_adaln`, which intentionally runs under `@torch.inference_mode()`; both returned tensors were therefore inference tensors. They are now cloned under an explicit `torch.inference_mode(False)` context at the training-step boundary, before entering the checkpointed video bank or output head. A runtime `torch.is_inference` guard verifies the conversion. No GGUF computation or training math was changed. The integrated hardware validation remains pending; rerun `python scripts/validate_image_training_step.py` after pulling this fix.


## Integrated real-AdaLN still-image training step — hardware pass — 2026-12-19

The user ran `python scripts/validate_image_training_step.py` on the GTX 1650 after the inference-mode tensor boundary fix. Result: `status=ok`, `test=real_gguf_still_image_training_step`. The run used real GGUF patchification and real `adaln_single` timestep conditioning from each sampled sigma, block 0, a synthetic two-token latent `[1,128,1,1,2]`, and synthetic projected text context `[1,16,4096]`. Both optimizer steps completed with finite losses (4.201189 and 5.013777), finite gradients across 24/24 parameter tensors, and all 24/24 LoRA parameter tensors updated. Step 2 had nonzero gradients in all 24 tensors. Peak CUDA allocation: 425,468,416 bytes; VRAM reserved: 499,122,176 bytes; process RSS: 1,343,004,672 bytes; elapsed: 19.549 seconds. Two steps required four block reloads (forward + backward); no working-set trim was triggered because only one block was tested.

This closes the integrated real-AdaLN training-step hardware validation, but it is only a one-block/two-token smoke-scale test. It does not validate real cached VAE latents, real Gemma/connector/caption-projection text conditioning, full 48-block execution, realistic image token counts, or dataset training.

**Next task from TODO:** hardware-validate a real cached image-VAE latent through `scripts/validate_single_image_patchify.py` (the trainer consumes cached CPU FP32 latents; do not implement or add a VAE). Then integrate and validate the cached Gemma → embeddings connector → caption projection path, ensuring the exact `[B,K,4096]` context supplied to video cross-attention. Keep the training loss display requirement documented for the eventual CLI training loop; do not add it to this validation runner.



## Real image latent exporter — implementation — 2026-12-19

Added `scripts/export_image_latents.py` in the trainer repository. This is deliberately a bridge to the existing read-only `lite_video` checkout, not a copied or new VAE implementation. It reuses `engine.i2v_preprocess.preprocess_reference_image`, `VAE.standalone_video_vae.runtime.StandaloneVideoVAE`, and the existing `management.settings.VIDEO_VAE` checkpoint setting. The exporter locates the inference checkout automatically by walking the source image path ancestors and checking for `engine/i2v_preprocess.py` (so an image under `WAN_VIDEO\\frames\\...` resolves to the `WAN_VIDEO` checkout). It also checks the known `WAN_VIDEO` and `pythonProject` checkout locations. Use `--inference-root` only when automatic discovery cannot find the checkout. The VAE checkpoint remains sourced from `management.settings.VIDEO_VAE` and can be overridden with `--vae`.

The exporter accepts one source image and target dimensions (default 256×256; both dimensions must be multiples of 32), applies the same Scalerack cover-resize/center-crop path as inference, encodes with the existing Video VAE, and writes a raw tensor `.pt` that the trainer's existing `torch.load(..., weights_only=True)` readers can load. It enforces CPU FP32, finite values, and exact `[1,128,1,H/32,W/32]` shape, verifies the saved file by loading it back, and writes a neighboring JSON metadata file. Default output is `cached_latents/<source-stem>.pt` in the trainer repository. No hardware execution has been claimed yet.

**Next hardware commands (run from the trainer repo root after pulling):**

```powershell
python scripts/export_image_latents.py --image "FULL_PATH_TO_ONE_REAL_TRAINING_IMAGE"
python scripts/validate_single_image_patchify.py --latent "cached_latents\\IMAGE_STEM.pt" --width 256 --height 256
```

Replace the image path and `IMAGE_STEM` with the actual source image filename. Keep width/height identical between export and validation. The first command creates the `.pt`; the second consumes that exact artifact. If the inference checkout is not at the documented default, add `--inference-root "FULL_PATH_TO_LITE_VIDEO_CHECKOUT"` to the exporter command. If the image is not intended to be 256×256, pass the same explicit `--width` and `--height` to both commands.


## Real still-image latent hardware validation — 2026-12-19

The user supplied a successful real-image run of `scripts/export_image_latents.py` using the vendored `inference/lite_video/` implementation and the configured LTX-2.3 Video VAE checkpoint. The saved latent was CPU FP32 `[1,128,1,8,8]`, finite, encoded in 5.651 s; peak CUDA allocation was 1,334,489,088 bytes and process RSS was 2,692,669,440 bytes.

The user then supplied a successful run of `scripts/validate_single_image_patchify.py --latent "cached_latents\\start_frame.pt" --width 256 --height 256`. It consumed that exact cached latent and used the real Sulphur 2 Q4_K_M GGUF BF16 `patchify_proj.weight` to produce finite CUDA hidden states `[1,64,4096]`; token geometry was `[1,64,128]`, position bounds `[1,3,64,2]`, elapsed time 0.5491 s, peak CUDA allocation 11,404,800 bytes, and RSS 869,933,056 bytes. This validates the VAE export and real-GGUF patchifier, not the diffusion objective.

## Real Gemma-to-video text conditioning implementation — 2026-12-19

Vendored the standalone LTX-2.3 `conditioning/embeddings_connector.py` implementation and package initializer under `inference/lite_video/conditioning/`. Added `trainer/image_text_conditioning.py` with the video-only path: custom llama.cpp Gemma3 49-layer capture, BF16 feature normalization, chunked BF16 aggregate caption projection on CUDA, GGUF video connector registers, and eight connector transformer blocks loaded one at a time. Audio conditioning is intentionally excluded because trainer audio is inference-only.

The connector executes in FP32 on CUDA for the GTX 1650 SM75 path. It is streamed block-by-block and trims the Windows process working set at the established seven-block boundary; it deliberately does not call `torch.cuda.empty_cache()`. The installed custom `llama-cpp-python` build must expose `llama_get_gemma3_layer_outputs`; this is an existing local dependency and must not be replaced with a stock wheel. Gemma settings are read from the vendored `management/settings.py` (`n_batch=512`, `n_ctx=1024`, 15 GPU layers by default).

Added `scripts/validate_real_image_text_conditioning.py`. It accepts the actual image caption, emits machine-readable progress with RSS/VRAM, and saves a CPU FP32 `text_context` tensor plus metadata for the training-step runner. The code and runner are committed, but the real Gemma/projection/connector hardware execution is **not yet validated**. Do not mark this milestone complete until the user supplies a successful result.


## Existing Modal feet_dataset preprocessing — 2026-12-19

The training dataset is the existing Modal volume `h3-models`, stored at remote root `/feet_dataset` (mounted as `/models/feet_dataset` in the earlier Modal workflow). Its exact layout is:

```text
feet_dataset/
    dataset.json
    images/
    captions/
```

`dataset.json` is a JSON array. Each record is `{"video":"images/<image filename>","caption":"<caption text>"}`. The manifest caption is the conditioning source; the same-stem `.txt` caption files are retained under `captions/` as part of the original dataset layout. Do not invent a new manifest format or require a separate prompt list.

Added `scripts/preprocess_image_dataset.py` to consume a local copy/mount of that exact dataset. It validates each manifest record and image path, then creates:
- `cached_latents/<image-stem>__<path-hash>.pt`: CPU FP32 LTX-2.3 image VAE latent.
- `cached_conditioning/<image-stem>__<path-hash>.pt`: CPU FP32 `text_context` from real Gemma capture, LTX aggregate projection and the eight streamed video connector blocks.

The script reuses the existing one-image VAE exporter and real conditioning runner rather than duplicating their implementations. It processes one manifest item at a time and invokes the VAE and Gemma stages as separate child processes. This is deliberate: Gemma's native allocations and model memory are released when its child process exits, before another image is processed. The trainer will consume the two cache files; it must not run Gemma for every training step/epoch.

Cache sidecar metadata records the source image fingerprint, exact caption hash, model asset fingerprints, target dimensions and cache paths. A current cache is skipped on subsequent runs; changed image/caption/model asset/dimensions cause regeneration. Use `--force` to rebuild regardless.

The script defaults to the existing Modal training bucket of 768×768 (one still-image frame); both dimensions must be multiples of 32. The 256×256 VAE path has been hardware-tested, but the 768×768 dataset resolution has not yet been measured on the GTX 1650. Start with `--limit 1` at 768×768 before preprocessing the full dataset.

**Download the existing Modal dataset first** to a new local destination (do not pre-create the destination directory, so Modal creates it as the dataset root), then preprocess it. Modal documents recursive folder downloads with `modal volume get`; see its [CLI reference](https://modal.com/docs/cli/latest/volume):

```powershell
modal volume get h3-models feet_dataset "C:\\Users\\User\\Desktop\\tests\\llm_chat_test\\feet_dataset"
```

The folder supplied to `--dataset-root` must contain `dataset.json`, `images/` and `captions/`:

```powershell
python scripts/preprocess_image_dataset.py --dataset-root "C:\\Users\\User\\Desktop\\tests\\llm_chat_test\\feet_dataset" --limit 1
```

After the one-record 768×768 check succeeds, run the same command without `--limit 1` to process every manifest record. The implementation is committed, but dataset-wide hardware execution is pending. Do not mark preprocessing hardware validation complete until the user supplies the final JSON summary.


### Local flat captioned_feet source support — correction

The user's actual local source folder `C:\\Users\\User\\PycharmProjects\\anotherVideo\\captioned_feet` is **not** the downloaded Modal volume and does not contain `dataset.json`, `images/` or `captions/`. It is a flat staging folder containing image files alongside matching same-stem `.txt` captions (for example, `feet_legs_001.jpg` and `feet_legs_001.txt`). The prior preprocessing implementation incorrectly required the Modal manifest layout even when pointed at this local folder.

Corrected `scripts/preprocess_image_dataset.py` to support both source layouts:
1. If `dataset.json` exists, use the canonical Modal manifest and resolve its `images/` paths; still require `images/` and `captions/`.
2. If no manifest exists, scan root-level image files and require each image's same-stem `.txt` caption. Captions are read as UTF-8 with BOM support. No manifest is required or fabricated for this local flat source.

The output JSON now reports `dataset_format` as `flat_image_caption_pairs` or `modal_manifest`. Hardware execution of this corrected local-folder path is pending.


## First real 768×768 dataset sample — hardware pass — 2026-12-19

The user ran the corrected flat-folder preprocessing command with `--limit 1` against `C:\\Users\\User\\PycharmProjects\\anotherVideo\\captioned_feet`. The preprocessor correctly selected `crossed_legs_feet_001.jpg` and its same-stem caption, exported the real LTX-2.3 image-VAE latent, then ran Gemma conditioning in a separate child process. Both cache artifacts were written under the trainer repository's `cached_latents/` and `cached_conditioning/` directories.

The real Gemma conditioning result was finite CPU FP32 `[1,1024,4096]`, using Gemma 3's 49-layer capture, the LTX-2.3 aggregate projection and all eight streamed Sulphur 2 video connector blocks. CUDA conditioning peak was 1,034,813,952 bytes allocated and 1,151,336,448 bytes reserved; Gemma conditioning took 40.9624 seconds. The complete one-sample preprocessing run took 52.5 seconds at 768×768. The final process RSS was 131,760,128 bytes after the child process completed.

This confirms the corrected flat-folder path, real 768×768 VAE export, real Gemma/video conditioning, and creation of both cache artifacts for one sample. It does **not** yet validate all 39 local pairs, the additional 20 historical Modal records, or training over the dataset. Next: run the same preprocessor command without `--limit 1` to process all records present in the local flat folder; then verify cache completeness before implementing dataset batching/gradient accumulation.
## Real 768x768 cached-image training step — hardware pass — 2026-12-19

The user supplied a successful GTX 1650 run of `scripts/validate_image_training_step.py` using the real cached VAE latent `[1,128,1,24,24]` and real cached Gemma/video text context `[1,1024,4096]`. The runner used the real Sulphur 2 GGUF patchifier, real `adaln_single` timestep conditioning, video block 0, 576 image tokens and two optimizer steps. Both losses were finite (4.144440 and 2.568606); all 24/24 LoRA parameter tensors updated across 229,504 trainable parameters, and step 2 had finite nonzero gradients in all 24 tensors. Peak CUDA allocation was 696,117,248 bytes, reserved VRAM 899,678,208 bytes, process RSS 1,365,344,256 bytes and elapsed time 24.0485 seconds. This validates the real cached-input training step at 768x768 for one block. It does not validate the full 48-block model at 768x768 or multi-image training.

## Twenty-image 768x768 preprocessing — hardware pass — 2026-12-19

The user ran `scripts/preprocess_image_dataset.py` against the flat local `captioned_feet` folder with `--limit 20`. The final JSON reported 20 records selected, 19 newly processed and one skipped because its cache metadata was current. The skip path is not a blind skip: `metadata_matches` requires the latent tensor, latent JSON sidecar, context tensor and context JSON metadata to exist, and checks the source-image fingerprint, caption SHA-256, model asset fingerprints and target dimensions. Thus all 20 selected records had current latent/context cache pairs according to the preprocessor's validation.

The newly processed samples use the real LTX-2.3 image VAE and real Gemma 3 49-layer capture, aggregate caption projection and all eight streamed Sulphur 2 video connector blocks. The final sample's text context was finite CPU FP32 `[1,1024,4096]`; its Gemma conditioning stage took 54.845 seconds. The complete 20-record run took 1,008.872 seconds (16m 48.9s). The run reports only 20 selected records because `--limit 20` was used; it does not establish that all images in the source folder were preprocessed.

**Next implementation milestone:** independently audit the 20 cache pairs, then implement dataset batching and gradient accumulation using cached tensors only (never rerun Gemma during training). Include live CLI step/current-loss/rolling-loss reporting and persisted loss history as already required in the TODO. Keep the initial training subset limited to these 20 records; expand later after the training loop is validated.
## Cached still-image dataset training loop — implementation — 2026-12-19

Added `scripts/train_image_dataset.py`. It reads the existing flat or Modal dataset through the preprocessor's own `load_dataset` and `cache_key` functions, defaults to the first 20 sorted records, and refuses to train if any selected cache pair is missing or stale. Preflight checks the cache sidecars and fingerprints, then loads and validates CPU FP32 finite image latents and projected text contexts. Gemma and the VAE are never executed during training.

The current model path deliberately uses one-image microsteps because `validate_image_latent` and the current AdaLN helper implement the single-image/single-sigma contract. `--gradient-accumulation N` groups N sequential image microsteps, scales each loss by the actual group size, accumulates gradients, and performs one optimizer update after the group. The training-step API now supports optional gradient clearing, optimizer stepping and loss scaling while preserving the existing one-step defaults.

The runner defaults to block `[0]` for the first dataset-loop integration test; pass an explicit block list to test more blocks. It defaults to one epoch over the first 20 sorted records. It appends per-image losses, rolling-10 mean, sigma, timestep and token count to `training_runs/loss_history.csv`, and emits JSON progress with current/rolling loss, RAM/VRAM, block reload and working-set trim data.

**First hardware command after pulling `trainer-dev`:**

```powershell
python scripts/train_image_dataset.py --dataset-root "C:\\Users\\User\\PycharmProjects\\anotherVideo\\captioned_feet" --limit 2 --gradient-accumulation 2 --blocks 0
```

This validates two real cached image/context pairs, a two-microstep accumulated gradient update through real Sulphur block 0, and live loss/history reporting. It is not yet a full 48-block or full 20-image training run. Hardware validation remains pending.
## Two-image accumulated dataset training — hardware pass — 2026-12-19

The user ran `scripts/train_image_dataset.py` successfully against the local flat `captioned_feet` folder with 2 selected cached samples, one epoch, `gradient_accumulation=2`, and video block `[0]`. The result reported 2 microsteps and exactly one optimizer update, confirming that the two single-image losses were accumulated before stepping. The run trained 229,504 LoRA parameters and wrote `training_runs/loss_history.csv`. Peak CUDA allocation was 696,117,760 bytes, reserved VRAM 899,678,208 bytes, process RSS 1,413,160,960 bytes, and elapsed time 24.33 seconds. No working-set trim was expected with one block selected.

This confirms the dataset cache preflight, two-sample iteration, sequential cached CPU FP32 latent/context loading, gradient accumulation, optimizer update and loss-history file path on the GTX 1650 at 768x768. It validates only block 0; it is not full-model training and does not establish 20-image or 48-block stability.

**Next hardware integration test:** exercise the same two-image / one-optimizer-update case through all 48 streamed video blocks at 768x768. This combines realistic 576-token image geometry with the full streamed transformer path while keeping the number of images small.\n\n## Optimizer-boundary resumable checkpoints — implementation — 2026-12-19\n\nUpdated the dataset trainer to atomically save `training_runs/checkpoints/latest.pt` immediately after every successful AdamW update. The checkpoint contains the streamed LoRA bank's CPU FP32 master tensors, AdamW optimizer state, epoch and next accumulated-group cursor, exact shuffled sample order, optimizer/microstep counters, rolling loss window, Python RNG state, Torch CPU RNG state and all CUDA RNG states. This makes resume continue at the next accumulation group rather than replaying already-applied updates.\n\nAdded `--resume` and `--checkpoint PATH`. Resume validates the selected dataset images, GGUF fingerprint, block IDs, rank, resolution, accumulation, learning rate, trim interval and seed before loading the checkpoint. The default checkpoint path is `training_runs/checkpoints/latest.pt`. Writes go to a sibling temporary file and are atomically promoted with `os.replace`. The `StreamingVideoLoRABank` now exposes strict state save/load methods that verify block IDs, parameter names, shapes and dtypes.\n\nHardware validation is pending. A process that already imported the previous version of `train_image_dataset.py` cannot acquire checkpointing from a file edit while it is running; this implementation applies to a new process.\n

## Inference-compatible SafeTensors adapter export — implementation — 2026-12-19

The dataset trainer exports the trained video-only LoRA after every successful optimizer update in the exact tensor-key layout used by the reusable inference loader `pipelines/runtime/lora.py` in `ziyaad30/lite_video`. Each update creates a distinct numbered file, for example `adapter_001.safetensors`, `adapter_002.safetensors`, rather than replacing a single adapter. Keys use `diffusion_model.transformer_blocks.<block>...` naming for `attn1`, `attn2` and `ff` projections, with `.alpha` entries. Export validates that every trainable A/B factor maps to an inference key and fails rather than dropping an unmapped tensor.

The default filename prefix is `training_runs/checkpoints/adapter.safetensors`; the numbered files are written beside it. Snapshot numbering uses the optimizer-update count where available and advances past any existing filename to avoid overwriting previous snapshots, including when a fresh run reuses the same output directory. The separate resumable optimizer/RNG checkpoint remains `training_runs/checkpoints/training_state.pt`. Progress JSON reports the exact snapshot path and index; final JSON reports the latest adapter created by that process.
The exporter mapping includes the optional `attn2.to_gate_logits` projection. The user's independent structural checker subsequently reported 576/576 matched transformer pairs, zero unmatched targets, zero shape mismatches and a successful numeric projection for the then-current rank-2 adapter. Full generation validation remains separate.

Hardware validation of multiple sequential numbered snapshots remains pending.

## Automatic all-48-block training default — 2026-12-19

Corrected the dataset trainer default: `--blocks` now defaults to `list(range(48))`, so a normal training command automatically creates LoRA parameters for and streams all 48 Sulphur 2 video transformer blocks. Users should not need to enumerate block IDs. The optional `--blocks` argument remains available for intentional reduced-block smoke tests only. The default training command should omit `--blocks`; full 48-block GTX 1650 execution is still a hardware validation milestone, not yet claimed as passed.


## Numbered SafeTensors adapter snapshots — implementation — 2026-12-19

Updated `scripts/train_image_dataset.py` so each successful optimizer update exports a distinct inference adapter file using the configured `--adapter` path as a prefix. The default produces `training_runs/checkpoints/adapter_001.safetensors`, `adapter_002.safetensors`, etc. Snapshot numbering follows the optimizer-update count when that filename is free; if it already exists (for example, starting a fresh run in a directory containing previous snapshots), the exporter advances to the next unused number. Existing adapter files are never overwritten.

The separate resumable `training_state.pt` checkpoint remains unchanged and continues to be saved after every optimizer update. Progress JSON now reports the exact numbered adapter path and snapshot index; final JSON reports the latest adapter produced by that process. `--adapter` remains configurable and supplies the base filename/prefix. This implementation does not change a process that is already running; pull the branch before starting the next training run.

Hardware validation of multiple sequential snapshots and independent loading of each snapshot remains pending.


## Paired training snapshots and dataset-growth resume

The still-image trainer now writes a matching numbered pair after every successful optimizer update:
- `training_runs/adapters/adapter_NNN.safetensors`
- `training_runs/checkpoints/training_state_NNN.pt`

Both files share one collision-safe index. The adapter is inference-only; the PyTorch checkpoint contains the LoRA bank, AdamW state, epoch/cursor, shuffled order, counters, rolling losses, RNG states, training configuration and the dataset image list. Existing files are never overwritten. When resuming an older checkpoint while newer snapshots already exist, the next update uses the next unused paired index; the filename index is a snapshot sequence, while `optimizer_updates` remains the actual optimizer-step counter.

To resume, pass the exact checkpoint file with `--checkpoint PATH --resume`. The saved dataset may be extended: every image recorded by the checkpoint must still exist in the current selected dataset, but new images may sort anywhere. If images were added, the old order and cursor are discarded, the current dataset is shuffled afresh at the saved epoch, and the restored LoRA/AdamW/counters/RNG continue. Removing an old image or changing the GGUF/training configuration remains a hard mismatch. Old format-version-1 checkpoints remain readable when their original configuration matches.

Default output folders are `training_runs/adapters/` and `training_runs/checkpoints/`. This implementation has not yet been hardware-validated; do not claim paired snapshot/resume behavior as passed until the user supplies a real run result.


## Legacy training_state.pt resume — compatibility and collision fix — 2026-12-19

The current `scripts/train_image_dataset.py` accepts both format-version-1 legacy checkpoints and format-version-2 paired snapshots. For a legacy checkpoint, the saved image list is read from `config.images`; that field is excluded from the strict training-configuration comparison, then checked separately to ensure all saved images remain in the current selected dataset. The old shuffled order/cursor is retained when the dataset is unchanged. The legacy snapshot sequence falls back to the saved optimizer-update count, and subsequent updates are written as paired numbered files under the current `adapters/` and `checkpoints/` folders.

A review found that the collision scan in `next_snapshot_pair_paths` did not increment its candidate index when a filename was already occupied, which could loop indefinitely on a collision. Fixed by incrementing the index after each occupied pair. This fix is committed; actual Windows/CUDA resume from the user's legacy checkpoint remains pending and must be verified before claiming hardware validation.

To resume the old checkpoint, pass its exact path with `--checkpoint ... --resume`, and repeat the original dataset root and training/model settings. The checkpoint's configuration comparison remains strict; use the same selected image set for a faithful continuation. Dataset additions are supported only when the new selected set contains every image saved in the checkpoint, and all new samples must already have valid latent/context cache pairs.


## Initial 10-image top-view feet LoRA proof-of-concept — 2026-12-19

**Purpose and scope**

The user explicitly defined this as a small first experiment: train on **10 top-view feet images** only, to establish whether the still-image LoRA pipeline learns the target visual concept. This is a proof-of-concept for pipeline/LoRA usefulness, not the final dataset, not a broad multi-angle feet training run, and not a claim that the final LoRA is already good.

**Current run command — exact user-approved command**

```bat
python scripts/train_image_dataset.py --dataset-root "C:\Users\User\PycharmProjects\anotherVideo\captioned_feet" --epochs 5 --gradient-accumulation 2
```

Do not replace the dataset path, epochs, accumulation, or add flags based on guesses. The user specifically corrected the command to this exact form.

**Important selection caveat**

The current `scripts/train_image_dataset.py` defaults `--limit` to 20 sorted records. Therefore, this exact command selects up to 20 records, not necessarily exactly 10. The intended experiment remains 10 top-view feet images. Check the actual selected record count and filenames in the run output before claiming the experiment used exactly ten. If the folder contains more than ten eligible records, the command needs an explicit limit of 10 for a strictly controlled ten-image run; do not silently alter the user's supplied command.

**Training-log interpretation context**

The CSV columns `epoch, optimizer_step, micro_step, image, loss, rolling_loss_10, sigma, timestep, token_count` describe per-image microsteps and accumulated optimizer updates. With `--gradient-accumulation 2`, two image microsteps contribute gradients before an optimizer update. Loss fluctuates per image; assess the rolling trend and, most importantly, test saved adapters in generation against the base model. A lower loss alone does not prove that the feet LoRA works.

**Current observed sample rows supplied by the user**

The first five rows were from epoch 1 and showed:
- Images: `foot_010.jpg`, `foot_005.jpeg`, `foot_003.jpeg`, `foot_007.jpg`, `foot_006.jpeg`.
- Five microsteps and three optimizer-step labels (the third accumulation group was only partially represented in the supplied excerpt).
- Rolling loss moved from approximately 0.9212 to 0.7674 over those five rows; this is too little data to draw a training-quality conclusion.
- Token count was 576 for each image.


## Tkinter context menus and RAM metric clarification — 2026-12-19

Updated `beta_train_gui.py` on `trainer-dev`:
- Every editable path field and numeric setting field now has a Windows right-click menu for Cut, Copy, Paste and Select all. Ctrl+A also selects all in these fields.
- The read-only live event log has right-click Copy and Select all, plus Ctrl+A. Paste/Cut are intentionally omitted because the log is read-only.
- Renamed the RAM card from "SYSTEM RAM" to "TRAINER PROCESS RSS". The JSON `ram_rss_bytes` metric is collected inside the trainer child process, so it excludes the Tkinter parent process and is not total system RAM. The reported working-set trim release is likewise measured for the trainer process.
- The user's observation that GUI-launched training appears to use more memory than the command-line run remains a follow-up investigation. Measure parent and child RSS separately before attributing the difference to Tkinter or the trainer.

No training algorithm, cache, checkpoint, or LoRA behaviour was changed. GUI interaction has not yet been runtime-tested on the user's Windows machine; pull and verify the right-click menus there.


## Tkinter preprocessing tab — implementation — 2026-12-19

Added a second `Preprocessing` tab to `beta_train_gui.py` using `ttk.Notebook`. The existing Training tab retains its current controls and live training layout. The new tab launches the existing `scripts/preprocess_image_dataset.py` as a separate subprocess; preprocessing logic remains in the CLI script and is not duplicated in the GUI.

The preprocessing tab exposes the source dataset folder, latent cache directory, conditioning cache directory, Video VAE, Gemma GGUF, connector projection, Sulphur GGUF, width, height, image limit, Gemma GPU-layer count and force-rebuild option. Defaults mirror the current preprocessor configuration: local `captioned_feet` source path, repository `cached_latents/` and `cached_conditioning/`, model paths from `inference/lite_video/management/settings.py`, 768×768, all images (limit 0), configured Gemma GPU layers, and force disabled.

The tab has its own output log, stage/status display and stop control. To avoid competing GPU/model workloads, the GUI prevents starting preprocessing while training is active and prevents starting training while preprocessing is active. Existing cache files are preserved when a preprocessing process is stopped; completed samples remain cached.

Implementation is committed, but GUI runtime validation on the user's Windows machine is still pending. Verify the displayed default source folder and model paths before starting a full preprocessing run.


## GUI loss-history persistence and dark notebook — implementation — 2026-12-19

Updated `beta_train_gui.py` on `trainer-dev`:
- The Loss trend panel now loads the configured CSV on application startup. It reads the existing `loss` and `rolling_loss_10` columns, draws the latest 120 loss values, and restores the latest numeric loss labels.
- The GUI polls the selected CSV once per second. This detects both edits to the Loss CSV path and appended training rows, so the graph can update during training and after a restart.
- Starting a training process reloads the configured CSV instead of clearing the graph. The trainer appends to the configured CSV, so existing history remains visible.
- The ttk Notebook now has dark inactive/selected tab backgrounds, readable light tab text, and a zero-border dark notebook surface to remove the bright outline.

Validation: source-level anchor checks passed during the edit. Tkinter rendering and live file-refresh behaviour have not been run in the user's Windows environment; verify visually after pulling.


## GUI-vs-CLI RAM discrepancy — checkpoint resume retention — 2026-12-19

Code inspection identified a concrete GUI/CLI execution mismatch and a persistent CPU-memory retention issue:

- The GUI selected the newest existing `training_state_*.pt` checkpoint and automatically enabled `--resume` whenever that file existed. The CLI trainer defaults to a fresh run unless `--resume` is explicitly supplied. Therefore, the GUI could silently run a resume while the equivalent CMD command ran fresh.
- `load_training_checkpoint()` deserializes the entire checkpoint onto CPU. It restores the LoRA bank and AdamW optimizer, then returns the original checkpoint dictionary. The caller kept that dictionary in the local `saved` variable for the entire training loop, retaining an additional copy of checkpoint bank/optimizer tensors after restoration. On a full 48-block rank-2 run, this is avoidable persistent CPU RAM.

Fix committed:
- GUI resume checkbox now defaults OFF; resume must be explicitly selected.
- After restoring checkpoint state, the trainer extracts only scalar counters, the small sample-order list and resume cursor, deletes the deserialized checkpoint dictionary and runs garbage collection before entering training.
- No model, optimizer, gradient, dataset, or training algorithm behavior was changed. Explicit resume remains supported.

This is a source-level root cause for additional GUI-run memory when an existing checkpoint caused automatic resume, but the exact number of bytes saved depends on the user's checkpoint. Runtime RAM comparison still needs to be measured on the user's Windows/CUDA environment after pulling.


## Tkinter dataset-path persistence — implementation — 2026-12-19

Updated `beta_train_gui.py` on `trainer-dev` so the desktop application remembers both dataset-folder fields between launches:
- The Training tab restores the last selected/typed dataset root. On a first launch with no saved setting, the field remains blank as before.
- The Preprocessing tab restores its own source dataset folder. On a first launch, it retains the existing `captioned_feet` default.
- Settings are stored locally in `%APPDATA%\\SulphurLoRATrainer\\gui_settings.json` on Windows (standard per-user config directory on other platforms), not in a web UI or repository file.
- Changes are saved as the fields are edited using Tkinter `StringVar.trace_add`; writes use a temporary file plus `os.replace` to avoid partial settings files.

Only the two dataset-folder paths are persisted in this change. Other controls retain their existing startup defaults. Source-level implementation is committed; verify on Windows by selecting each folder, closing the GUI, and reopening it.


## Forward/backward boundary working-set trim — implementation — 2026-12-19

The user observed large Windows working-set releases during training and identified the forward-to-backward transition as the likely point where reclaimable pages accumulated. Source review confirmed that the streamed bank reset its seven-block counter at the end of forward and again at backward start, without performing a trim at that boundary.

Implemented on `trainer/video_streaming.py` and `trainer/image_training_step.py`:
- After the forward pass has produced the loss, call `bank.trim_before_backward()` immediately before `bank.begin_backward_recompute()` and `loss.backward()`.
- The boundary trim uses the same `trim_working_set()` helper (Python GC plus Windows `EmptyWorkingSet`; no CUDA cache clearing).
- It emits the existing `working_set_trim` progress event with phase `forward_to_backward`, and increments the cumulative trim-event count.
- The normal seven-completed-block trim cadence remains intact during forward and backward. The boundary trim does not replace or alter either cadence.
- The Tkinter event log identifies this event as “Working-set trim before backward”.

The trim does not delete live autograd tensors or release their ownership; Windows may page out resident pages and fault them back in when backward needs them. The expected benefit is a lower resident working set at the transition, with possible extra page-fault cost. Windows/CUDA runtime validation and backward timing comparison remain pending.


## Tkinter preprocessing failure reporting — 2026-12-19

Source review found that the CLI preprocessor already emitted a structured JSON error for validation failures such as a missing same-stem caption file. The GUI appended that JSON to its output log and briefly set the status to Failed, but it never displayed a dialog. When the process-exit event arrived, it overwrote the failure status with a generic exit-code label. This made a real validation error easy to miss.

Updated `beta_train_gui.py`:
- Store the structured error payload received from the preprocessor.
- Translate common dataset validation errors into readable messages; a missing caption now displays **Missing caption file:** followed by the exact expected path.
- On a nonzero process exit, show a native Tkinter error dialog with the structured error. If no structured error was emitted, include the final subprocess output lines as a fallback.
- Keep the status at **Failed — see error details** rather than replacing it with a generic exit code.
- Track the subprocess object in the reader thread directly and distinguish a user-requested stop from an unexpected failure.

No preprocessing, cache, VAE, Gemma, or training logic was changed. Source-level checks confirmed the new error storage, readable missing-caption message, and failure dialog. Runtime validation in the user's Windows Tkinter environment remains pending; test by temporarily removing one image's matching caption file, run preprocessing, confirm the dialog names that exact caption path, then restore the file.


## Flask trainer web interface — 2026-12-19
Added `web_train_app.py` as the primary local interface while preserving `beta_train_gui.py` as a fallback. The browser workspace uses a compact two-column studio layout: training/preprocessing controls on the left and live status, metrics, current operation and a bounded activity log on the right. Advanced seed/resume controls are collapsed by default.

The Flask layer supervises the existing `scripts/train_image_dataset.py` and `scripts/preprocess_image_dataset.py` as separate subprocesses. It does not import or change the training loop. The existing options and defaults are carried over, including the seven-block trim interval and resume being opt-in. Settings are saved atomically under the user's per-user config directory in `web_settings.json`, separately from the Tkinter settings.

Error handling records structured JSON error payloads, preserves the failed state when the child exits nonzero, and creates a fallback error when a process exits unsuccessfully without a structured payload. The frontend presents a persistent, readable error banner and retains the bounded activity log. Werkzeug's routine access logger is set to ERROR, while Flask application exceptions remain logged. The server runs with debug and reloader disabled to avoid duplicate supervisor processes.

Source implementation only. Flask installation, Windows browser rendering, deliberate missing-caption failure, and GPU training start/stop remain to be validated on the user's machine.


Preprocessing progress refinement: the preprocessor's cache-skip and sample-complete JSON events now include the selected dataset total as well. This lets the web UI calculate accurate sample progress even when the first records are already cached; it changes event metadata only, not cache decisions or preprocessing work.


## Flask live loss chart — 2026-12-19

Updated `web_train_app.py` on `trainer-dev` with a live loss-history panel. The new `/api/loss-history` endpoint reads the currently configured Loss CSV, tolerates missing/partially written or malformed rows, and returns the most recent 500 valid samples. The browser polls this endpoint alongside process status and draws per-image loss plus `rolling_loss_10` on a responsive high-DPI canvas. Existing CSV history is loaded when the page opens, so a prior run remains visible; the chart follows the selected CSV path after training settings are submitted. The chart uses the CSV's `micro_step` column for the horizontal axis because loss is recorded per image microstep, while optimizer steps can repeat across gradient-accumulation samples.

No training loop, loss calculation, checkpoint, optimizer, LoRA rank, or memory behavior was changed. Source implementation is committed. Browser rendering and live refresh during a real Windows/CUDA training run have not been validated yet; confirm the chart appears and advances before relying on it for the next run.


## Current sample display fix — 2026-12-19

Fixed `web_train_app.py` progress parsing so block-level `block_progress` events that do not carry an `image` field retain the most recently reported sample filename. Previously, the initial `training_sample_started` event populated the filename, but subsequent transformer block progress events replaced the progress object with `image=None`, causing the UI to fall back to `—` while training was busy. No trainer or training behavior changed. Windows browser verification remains pending.


## Backward-pass working-set trim progress display — implemented

Updated `web_train_app.py` so a `working_set_trim` event is retained as the latest activity and written to the activity log, but does not replace the current progress object. The live percentage, completed/total counters, current stage and active sample therefore remain unchanged while the backward-pass trim occurs.

The actual trim operation, forward/backward boundary trim, seven-block cadence, and training loop are unchanged. Windows browser verification remains pending.


## Training-state checkpoint retention — implemented

Added a configurable **Keep last N training states** control to the Flask training interface and CLI trainer. The default is **3**; values below 1 are rejected before training starts.

After `save_training_checkpoint()` completes its temporary-file write and atomic `os.replace`, the trainer scans only the numbered `.pt` resume-checkpoint series associated with the selected checkpoint filename/prefix, sorts by the numeric suffix (not lexicographically), and removes older entries beyond the configured limit. New paired snapshot indices start after the highest existing adapter/checkpoint index, so a newly saved state remains the newest numeric entry even when resuming an older checkpoint with gaps in the existing sequence. Adapter `.safetensors` files are not included in this scan.

Renamed-checkpoint handling: if the user resumes from an unnumbered renamed file such as `my_feet_resume.pt`, that exact selected file is included as the seed checkpoint for the new `my_feet_resume_NNN.pt` series. If the renamed file retains a numbered suffix, it is found through the derived prefix. This avoids hard-coding the literal `training_state_` prefix while keeping cleanup scoped to the selected checkpoint series. Unrelated `.pt` files are not candidates.

Retention is called only after a successful atomic checkpoint save. A save failure therefore cannot trigger deletion. Individual deletion errors are reported in a machine-readable retention event and do not abort training. The progress parser treats both `working_set_trim` and the retention bookkeeping event as activity-only, so neither resets the live training progress.

No optimizer, gradient, LoRA, checkpoint payload, training order, trim implementation, or seven-block trim cadence was changed. Source-level verification is complete; Windows/CUDA runtime validation of retention ordering, renamed-checkpoint resume, and browser progress continuity remains pending.

## LoRA precision and target-module scope — verified 2026-12-20

This section records the intended local adapter design so future reviews do not mistake differences from the earlier Modal configuration for accidental implementation errors.

### FP32 adapter masters

- `StreamingVideoLoRABank` creates persistent CPU master parameters by cloning the LoRA parameters from each reconstructed block.
- The LoRA A/B layers are explicitly FP32; the frozen GGUF base remains quantized/mmap-backed, and the active CUDA compute path uses the configured compute dtype (FP16 in the user's GTX 1650 setup).
- FP32 LoRA masters and optimizer state are intentional for this CPU-master streaming architecture. They are not a requirement imposed by the GPU itself, nor do they imply that the base model is trained in FP32.
- Do not change adapter-master precision merely to match Modal's BF16 setting or reduce adapter file size. Any precision change requires a controlled numerical and memory comparison.

### Local video LoRA target groups

The local video block currently adapts 12 projection groups per block:

1. Self-attention: `attn1.to_q`, `attn1.to_k`, `attn1.to_v`, `attn1.to_out.0`.
2. Text cross-attention: `attn2.to_q`, `attn2.to_k`, `attn2.to_v`, `attn2.to_out.0`.
3. Self-attention gate logits: `attn1.to_gate_logits` (internally named `to_gate`).
4. Text cross-attention gate logits: `attn2.to_gate_logits` (internally named `to_gate`).
5. Video feed-forward input: `ff.net.0.proj` (internally `proj_in`).
6. Video feed-forward output: `ff.net.2` (internally `proj_out`).

The eight attention projections plus two gate projections plus two FFN projections are intentional. They are valid LTX video-transformer components, not arbitrary or misspelled targets. The local gate operation applies `2 * sigmoid(gate_logits)` per attention head. The video FFN applies the checkpoint's `ff.net.0.proj`, tanh-approximate GELU, then `ff.net.2`, with the block's FFN AdaLN and gated residual.

The previous Modal configuration used only the eight attention q/k/v/output projections. Therefore the local adapter is deliberately broader and is not architecture-equivalent to that Modal adapter. Additional gate/FFN capacity may help the target concept, but whether it improves feet anatomy or affects general appearance/realism must be judged from controlled Sulphur 2 T2V inference; do not claim that broader targeting is inherently better or worse.

### Evidence and validation boundary

- Source inspection on 2026-12-20 covered `trainer/video_streaming.py`, `trainer/video_attention.py`, `trainer/video_feed_forward.py`, `trainer/video_transformer_block.py`, `trainer/linear.py`, and the adapter export mapping in `scripts/train_image_dataset.py`.
- The repository's recorded full video-side block hardware validation reports exact dense-reference output parity, finite input gradients, and nonzero updates to all 24 LoRA A/B factor tensors across attention, gates and FFN for the tested block.
- This validates the tested block implementation and its gradients. It does not by itself prove every aspect of the full training objective, full 48-block optimizer run, or inference-loader compatibility. Keep those as separate validation claims.
- Do not describe the four extra groups as a bug merely because the Modal config omits them. Conversely, do not describe the local and Modal adapters as equivalent: target scope and parameter precision differ.


## Flask Run metrics — Batch-1 equivalent — 2026-12-20

Updated `web_train_app.py` on `trainer-dev`: the Run metrics card now displays **Batch-1 equivalent** instead of Process ID. Its value is the trainer's cumulative `micro_step` counter, formatted with thousands separators. Each microstep processes one image, so this is the number of batch-size-1 equivalent image steps completed; it is not the optimizer-update count. The process ID remains available in the Live activity metadata. This is a display-only change: training, gradient accumulation, optimizer updates and checkpoint state are unchanged. Browser/runtime verification remains pending.

## Flask inference-adapter retention — 2026-12-20

The later Flask implementation documented in TODO.md supersedes the earlier No web application scope statement above for the active trainer-dev branch. web_train_app.py is the primary local web interface; beta_train_gui.py remains the desktop fallback.

The trainer independently retains the newest numbered inference .safetensors snapshots. The default is 10, configurable through the Flask Training tab Advanced settings and the CLI --keep-last-adapters option. Existing resume-state .pt retention remains independently configurable and defaults to 3. Adapter cleanup matches only the configured adapter filename prefix and numbered suffix and runs only after successful export. The two file series are never cross-deleted. Windows runtime validation remains pending.


## Modal feet LoRA configuration comparison — 2026-12-21

The user supplied the configuration from the earlier Modal run. Preserve this as a comparison reference; it is not the configuration that the local custom trainer should blindly copy.

### Modal configuration facts

- Base model: `ltx-2.3-22b-dev.safetensors` (full-precision-format model checkpoint, quantized for that run with `int8-quanto`), not the local distilled Sulphur 2 Q4_K_M GGUF.
- LoRA: rank 16, alpha 16, dropout 0.0.
- Target modules: exactly eight attention projections: `attn1.to_k`, `attn1.to_q`, `attn1.to_v`, `attn1.to_out.0`, and the corresponding four `attn2` projections.
- Optimizer: `adamw8bit`; learning rate 1e-4; gradient accumulation 1; batch size 1; max grad norm 1.0.
- Mixed precision: BF16; gradient checkpointing enabled.
- Timestep sampling: `shifted_logit_normal`; `share_sigmas: true`.
- Dataset resolution bucket: 1184 x 672 x 1, i.e. a single temporal frame per training sample. The 576 x 576 x 49 dimensions belong to validation video generation, not the training dataset.
- Audio strategy is null. The supplied config has `skip_audio: false`, but it does not declare an audio training strategy or audio LoRA targets. Do not infer that this run trained audio LoRA.

### Exact target-module comparison

The local custom trainer intentionally has 12 projection groups per video block, not eight:

- Shared with Modal: four self-attention q/k/v/output projections and four text-cross-attention q/k/v/output projections.
- Additional local targets: two attention gate-logit projections (`attn1.to_gate_logits` and `attn2.to_gate_logits`) plus two video FFN projections (`ff.net.0.proj` and `ff.net.2`).

Thus the local trainer has **four additional projection groups**. The FFN accounts for two of them; the two attention gates account for the other two. This is the precise interpretation of the apparent “two modules less” difference: Modal omitted the two FFN projections, and it also omitted both gate projections. Do not describe the local trainer as having fewer targets.

### Important clarification: what "video strategy" means here

The Modal YAML sets `training_strategy.name: flexible` and supplies a `video` section with `is_generated: true`, while the dataset resolution bucket is `1184 x 672 x 1`. The final bucket dimension is the temporal frame count: one frame per training sample. The `576 x 576 x 49` dimensions are under validation and describe generated validation clips; they do not mean the training dataset contained 49-frame clips.

Therefore, describe Modal accurately as using the official LTX video-training pipeline/strategy on single-frame image samples. The local custom trainer also uses single-frame image latents through the video transformer. It is misleading to contrast Modal as "video training" and local as "image training" as though one used temporal training clips and the other did not. Neither supplied training configuration demonstrates multi-frame motion learning.

### Local custom trainer comparison and intentional differences

- Local run target: distilled Sulphur 2 Q4_K_M GGUF, with all 48 video transformer blocks streamed. It is not the same base checkpoint or quantization path as the Modal run.
- Local still-image objective: each cached image latent has one temporal frame (`[1,128,1,H/32,W/32]`); the current 768 x 768 setup yields 576 video tokens. Like the Modal run, this is single-frame image training through the video stream, not multi-frame motion training.
- Local compute is FP16 on CUDA, while persistent LoRA A/B master parameters and optimizer state are kept on CPU in FP32. This is intentional for the streamed low-VRAM implementation; do not change it to BF16 solely to imitate Modal.
- Local optimizer is PyTorch AdamW (not 8-bit AdamW), with weight decay 0.0 in the current training script. Learning rate 1e-4 matches the Modal config. The user's local run uses gradient accumulation 2, unlike Modal's 1. Local code does not currently expose Modal's max-grad-norm setting.
- Local rank 16 / alpha 16 gives the same LoRA scale `alpha / rank = 1` as Modal. The script currently sets alpha equal to rank; changing rank therefore changes alpha with it.
- Local audio LoRA is deliberately excluded. The trainable target is video-only.

### Correctness and validation boundary

Source review confirms that the local module construction, streamed LoRA bank, and SafeTensors export mapping agree on the same 12 local projection groups. The custom block includes video self-attention, text cross-attention, their optional gate-logit paths, and the video FFN. The local training step uses cached image latents and projected text context, computes video AdaLN/timestep conditioning, runs the video blocks and output head, and backpropagates the image velocity objective. The frozen GGUF base weights are not optimizer parameters; only the LoRA factors are trained.

The recorded one-block and all-48-block integration results validate important numerical/streaming components, but they are not a complete independent proof that every training choice is optimal or that the local and Modal training runs are directly comparable. Generation quality must still be judged with controlled Sulphur 2 inference tests. In particular, do not attribute the Modal clip's cleaner appearance or the local clip's noise to the extra four LoRA targets alone: base checkpoint, quantization, resolution, precision, optimizer, gradient accumulation, clipping and sampling details differ. Both supplied configurations train on single-frame image samples through an LTX video strategy.



## Modal-aligned attention LoRA targets — 2026-12-21

The video attention LoRA target set is being aligned with the user's Modal reference configuration. Modal trained only these eight projections per transformer block: `attn1.to_q`, `attn1.to_k`, `attn1.to_v`, `attn1.to_out.0`, and the corresponding four `attn2` projections. It did not train the attention gate projections or FFN projections.

The custom trainer now keeps both Sulphur gate projections active in the forward pass, using their original frozen GGUF weights, but constructs them in frozen-projection mode with no trainable LoRA contribution. The gate calculations are not removed or bypassed. Gate parameters are excluded from `lora_parameters()`, so the streamed LoRA bank and AdamW optimizer do not allocate/update gate adapters. The two FFN LoRA projections remain trainable for now; changing those is a separate decision because the current request specifically targets the self- and cross-attention gates.

The scheduler is intentionally unchanged: the custom trainer continues using its existing constant learning rate with no scheduler. Do not add a scheduler as part of this gate change. The streamed CPU master bank filters parameters by `requires_grad`, and its injection layout uses the same filter; otherwise frozen gate factors would accidentally be copied into the optimizer bank. The training checkpoint config includes a target-profile identifier so old checkpoints created with trainable gate adapters fail with an explicit config mismatch instead of a later opaque bank-layout or optimizer-state error. Start a fresh run for this target profile; do not resume an older checkpoint from before the gate change.

Validation runners were updated to treat gate projections as frozen while still checking dense-reference output parity through the real gate calculation. Earlier hardware results that reported gate LoRA updates describe the previous implementation and must not be cited as validation of this new frozen-gate configuration. A fresh real-GGUF GTX 1650 run is required before marking this change hardware-validated.

Expected effects: fewer trainable LoRA factors, smaller optimizer state and less LoRA gradient/update work. The frozen gate projection still requires its forward computation and input-gradient path, so do not promise a large speedup; measure actual step time and memory.

## Optional migration of pre-frozen-gate resume checkpoints — 2026-12-21

The trainer supports an explicit `--migrate-legacy-gate-checkpoint` opt-in when resuming a checkpoint created before the attention-gate LoRA freeze. Without this flag, checkpoint config validation remains strict and unchanged.

Migration is permitted only when the saved configuration matches the current expected configuration after removing the new `lora_target_profile` key. It validates every block's old bank layout and requires exactly four gate factors per block: `attn1.to_gate.lora_A/B.weight` and `attn2.to_gate.lora_A/B.weight`. It then removes those entries and the corresponding AdamW parameter IDs/state, preserving all other LoRA tensors, optimizer state, counters, dataset cursor/order, loss window and RNG state. The optimizer mapping relies on the saved bank's insertion order matching the original optimizer parameter construction order; the migration checks total counts and the exact current post-filter layout before loading.

The original checkpoint file is read-only; migration is performed on the in-memory deserialized copy. Before accepting the migration, the trainer creates a byte-for-byte sidecar backup named `<checkpoint>.pre_gate_migration.bak` (or verifies an existing sidecar is identical). This backup is outside numbered `.pt` retention. The next normal optimizer-boundary save writes a new checkpoint. Unexpected layouts, extra config differences, unsupported optimizer group layouts or mismatched tensor shapes fail closed.

The CLI opt-in is `--migrate-legacy-gate-checkpoint` and must be combined with `--resume`. GUI/web-interface exposure is not yet implemented. Run the synthetic CPU check with `python scripts/validate_legacy_gate_checkpoint_migration.py`. It verifies gate-factor removal, retained LoRA tensors and AdamW state alignment. This runner has been added but was not executable in the remote editing environment. A real GTX 1650 resume test remains required; do not claim the migration is hardware-validated until both checks pass.

The primary Flask UI also exposes a separate **Migrate older checkpoint (remove old gate LoRAs)** checkbox under Advanced settings. It is passed only together with Resume; enabling it without Resume is rejected. The Tkinter fallback does not yet expose this option; use the Flask interface or CLI for legacy migration.


### Resume event logging follow-up — 2026-12-21

A resume-path regression was fixed: the checkpoint dictionary was deleted after restoring its state to release its large CPU tensors, but the subsequent `checkpoint_resumed` event still attempted to read migration metadata from that deleted local. The trainer now copies the three small migration metadata values before deleting the checkpoint dictionary and logs only those copied values. This affects event reporting after a successful state restore; it does not change the migration contents or optimizer restoration.
