# TODO

## Beta desktop GUI
- [x] Make resume explicitly opt-in in the GUI so a fresh GUI run matches the CLI default; release the deserialized checkpoint tensor copy immediately after restoring state to avoid retaining a second CPU copy of the LoRA bank and AdamW state throughout training.
- [x] Add `beta_train_gui.py`, a dark-mode Tkinter front end that launches the existing trainer as a subprocess.
- [x] Display per-block forward/backward progress, LoRA-bank initialization, sample identity, optimizer/checkpoint events, loss and RAM/VRAM metrics.
- [x] Make epoch count user-configurable, expose exact resume checkpoint path and adapter output filename/prefix.
- [x] Bound GUI event processing per UI tick to keep Tk responsive during dense block-progress output.
- [ ] Run and validate the GUI in the user's Windows CUDA environment.

Read `dev_notes.md` before changing implementation.

## Phase 0 — repository conversion
- [x] Add beta dark-mode desktop GUI (`beta_train_gui.py`) as a subprocess front end; keep the CLI trainer as the single training implementation.
- [x] Expose fine-grained LoRA-bank initialization, forward/backward block reload, sample, optimizer-update, checkpoint and memory progress to the GUI.
- [x] Create isolated `trainer-dev` branch.
- [x] Remove the chat application, Flask backend and all browser UI assets.
- [x] Remove Flask dependency.
- [x] Add trainer architecture documentation.
- [x] Add generic frozen-linear + LoRA autograd prototype.
- [x] Add synthetic CPU reference tests.
- [ ] Run tests in the user's Windows CUDA environment.

## Phase 1 — prove real quantized linear backward
- [x] Inspect GGUF tensor metadata and quantization block layouts using the existing inference reader/tests.
- [x] Add mmap-backed GGUF tensor references and one-tensor-at-a-time dequantization.
- [x] Reuse the upstream GGUF quantization decoder for one selected Q4_K_M-model tensor at a time; preserve each tensor's own GGML type.
- [x] Validate selected tensor element count, PyTorch orientation and dequantized shape against the existing inference naming/layout contract.
- [ ] Add exhaustive quantization-block alignment/stride checks for every GGML type used by the target checkpoint.
- [x] Implement real Q4_K_M forward and input-gradient operations for a selected attention projection.
- [x] Compare real projection output against the FP32 dequantized `F.linear` reference, including its GGUF bias.
- [x] Add finite-difference checks for LoRA A/B gradients in the real-GGUF projection runner.
- [x] Add one concise manual integration command with stage progress and RAM/VRAM measurements.
- [x] Add repeated real-GGUF LoRA optimizer steps with per-step loss/timing and RAM/VRAM reporting.
- [ ] Measure and assess peak VRAM, system RAM and transfer/dequantization time over longer training runs.
- [ ] Verify temporary projection weights are not retained between calls.

## Phase 2 — training memory strategy
- [x] Add non-reentrant activation checkpointing and verify recomputation/gradient parity for one complete video block.\n- [x] Implement a CPU-master video LoRA bank and per-invocation block-object reconstruction with checkpoint-driven reverse-order backward reload (prototype; hardware validation pending).
- [x] Add an all-48-block streamed checkpoint integration path with per-block initialization and reload progress events (hardware validation pending).
- [x] Report reload progress independently for each forward and backward pass; retain a separate cumulative reload counter.
- [x] Apply the 7-block process working-set trim cadence during bank initialization and streamed forward/backward block reconstruction; report trim RSS before/after.
- [x] Validate all-48-block streamed reload on the GTX 1650 (192/192 reloads across two forward/backward optimizer steps; realistic sequence lengths remain pending).
- [x] Implement per-block activation recomputation without retaining the block's internal forward activations.\n- [ ] Validate activation/memory savings at realistic video sequence lengths.
- [ ] Measure activation and gradient memory for realistic sequence buckets, comparing resident and streamed execution.
- [ ] Select optimizer/state placement from measurements; do not assume bitsandbytes is required.

## Phase 3 — Sulphur 2 paired-block backward

Current implementation: real-GGUF video self-attention has passed the user's GTX 1650 integration run. Audio is intentionally excluded from LoRA training; see AUDIO_ARCHITECTURE_NOTES.md for reference notes only.
- [x] Implement GGUF-backed video self-attention forward with LoRA on q/k/v/output (and optional gate) projections, split RoPE, Q/K RMS normalization and SDPA.
- [x] Validate real video self-attention forward parity, backward gradients and optimizer updates on the user's GTX 1650.
- [x] Implement GGUF-backed video text cross-attention with video Q, text K/V, Q/K RMS normalization, optional per-head gate and SDPA.
- [x] Validate video text cross-attention forward parity, video/context gradients and LoRA updates on the user's GTX 1650.
- [x] Implement query AdaLN, prompt K/V modulation and gated residual around video text cross-attention in a video-only block-prefix module.
- [x] Validate the integrated video text cross-attention block prefix on the user's GTX 1650.
- [x] Compose video self-attention and video text cross-attention in their real block order, including self-attention AdaLN/RoPE/residual and text-attention prompt modulation/residual.
- [x] Validate the composed video self-attention + text cross-attention prefix on the user's GTX 1650 (exact parity; all 20 attention LoRA factors updated).
- [x] Implement and hardware-validate video FFN forward/backward with AdaLN scale/shift/gate, tanh-approximate GELU, and LoRA on both FFN projections.
- [ ] Verify one complete paired video/audio block against a reference.

- [ ] Validate the complete video self-attention + text cross-attention + FFN block on the user's GTX 1650.\n\n## Phase 4 — still-image LoRA training
The target dataset is still images, not long video clips. Reuse the video-side transformer path with the correct single-image latent/patchification contract. Audio LoRA training is excluded.
- [x] Add a fast one-block, one-frame geometry smoke test (synthetic hidden states only; not image-VAE validation).
- [x] Audit the still-image latent shape, channel/token ordering, frozen `patchify_proj` dimensions and one-frame position-grid convention against the read-only inference reference; implement latent validation/packing and real-GGUF patchifier projection.
- [x] Copy the required LTX-2.3 image preprocessing and standalone Video VAE source from `ziyaad30/lite_video@standalone_sulphur2-dev` into `inference/lite_video/` in this trainer repository. `scripts/export_image_latents.py` imports this in-repository copy and saves a verified CPU FP32 `[1,128,1,H/32,W/32]` `.pt` plus JSON metadata; model weights remain external.
- [x] Hardware-run `scripts/export_image_latents.py` on the user's real 256×256 image: actual LTX-2.3 VAE produced finite CPU FP32 `[1,128,1,8,8]` latent in 5.651 s; peak VRAM 1,334,489,088 bytes and RSS 2,692,669,440 bytes.
- [x] Validate that exact cached latent through `scripts/validate_single_image_patchify.py`: real Sulphur 2 BF16 `patchify_proj` produced finite CUDA `[1,64,4096]` hidden states with position bounds `[1,3,64,2]`; 0.5491 s, peak VRAM 11,404,800 bytes, RSS 869,933,056 bytes.
- [x] Implement the LTX linear flow-matching path and velocity target for still-image tokens: `x_sigma=(1-sigma)*x0+sigma*noise`, target `noise-x0`, timestep `round(sigma*1000)`, full-image unweighted MSE.
- [x] Implement the official LTX `shifted_logit_normal` and `uniform` timestep samplers, including sequence-length-dependent shift and default parameters; add a CUDA/CPU distribution-range runner. The current LTX-2 trainer config defaults to `shifted_logit_normal`.
- [x] Define the initial single-image latent `[1,128,1,H/32,W/32]` and already-projected text-context `[1,K,4096]` input contracts. Full cached Gemma/connector contract remains pending.
- [x] Compose the still-image flow-matching objective, real GGUF patchifier, streamed video LoRA blocks, frozen GGUF output head and optimizer update into a one-image training-step API. Hardware integration check is pending.
- [x] Implement the frozen real-GGUF video `adaln_single` timestep embedder and distinct output timestep-embedding path in `trainer/adaln_timestep.py`.
- [x] Hardware-validate `scripts/validate_real_adaln_timestep.py` on the GTX 1650: exact parity (0.0 max error) against the independent inference-formula reference; finite `[1,1,9,4096]` / `[1,1,4096]` outputs; peak VRAM 311,795,712 bytes.
- [x] Wire validated real AdaLN outputs into `run_still_image_training_step`, generated from the exact sampled sigma.
- [x] Hardware-validate the integrated real-AdaLN training step with `scripts/validate_image_training_step.py` on the GTX 1650: two optimizer steps, finite losses/gradients, all 24/24 LoRA tensors updated, real GGUF AdaLN, peak VRAM 425,468,416 bytes, reserved VRAM 499,122,176 bytes, RSS 1,343,004,672 bytes, elapsed 19.549 s. Test geometry: block 0, two synthetic latent tokens, synthetic `[1,16,4096]` text context. Real cached VAE latents and Gemma conditioning remain pending.
- [x] Hardware-validate `scripts/validate_image_training_step.py` with the real cached 256×256 VAE latent `[1,128,1,8,8]` and cached projected video text context `[1,1024,4096]`: two optimizer steps, finite losses/gradients, all 24/24 LoRA tensors updated, real GGUF AdaLN, 64 image tokens, peak VRAM 513,474,560 bytes, reserved VRAM 652,214,272 bytes, RSS 1,364,152,320 bytes, elapsed 21.4587 s. This confirms cached real conditioning is consumed by the training step; live Gemma/connector integration into the same runner remains pending.
- [ ] Add trainer-style live loss reporting to the eventual training loop: display the current step and loss during training, with a rolling/averaged loss so progress is readable; persist loss history for later review. This is a CLI training-progress requirement, not a web UI.
- [x] Implement the frozen real Gemma 49-layer capture → BF16 aggregate caption projection → eight-block streamed video embeddings connector path in `trainer/image_text_conditioning.py`; audio branch deliberately omitted. Add `scripts/validate_real_image_text_conditioning.py` to save CPU FP32 `[1,K,4096]` context and report progress/RAM/VRAM. Hardware validation is pending.
- [x] Hardware-run real Gemma/video conditioning with an actual image caption: successful GTX 1650 run produced finite CPU FP32 `[1,1024,4096]` cached context using real 49-layer capture, BF16 aggregate projection and all eight streamed video connector blocks; peak VRAM 1,034,813,952 bytes allocated / 1,151,336,448 bytes reserved, elapsed 40.9624 s.
- [x] Implement sequential single-image microsteps with gradient accumulation and cached-dataset iteration in `scripts/train_image_dataset.py`; hardware validation of multi-image accumulation remains pending.
- [x] Earlier synthetic-zero-AdaLN baseline passed (two optimizer steps; all 24/24 LoRA tensors updated); superseded by the real-AdaLN validation above.
- [ ] Save adapters in the format consumed by the existing inference runtime.
- [ ] Verify a trained adapter using the independent inference implementation.

## Inference memory reference
- [x] Record the established 7-block working-set trim interval and tested overrides in `INFERENCE_MEMORY_NOTES.md`.

## Hardware constraints
- [ ] GTX 1650 4 GB VRAM; FP16 CUDA compute initially, FP32 LoRA master parameters.
- [ ] 16 GB system RAM; ordinary CPU memory by default, no full-model pinning.
- [ ] Never claim the complete trainer fits or is performant until measured.


## Dataset preprocessing and conditioning cache

- [x] Add `scripts/preprocess_image_dataset.py` for the existing Modal `feet_dataset` layout: read the `dataset.json` array with `video: "images/<filename>"` and inline `caption`, resolving each image under `images/` and requiring the sibling `captions/` directory.
- [x] Generate both CPU FP32 image-VAE latent caches and CPU FP32 Gemma → LTX projection → eight-block video-context caches, keyed by the manifest image path.
- [x] Process records sequentially and run VAE export and Gemma conditioning in separate child processes, so Windows releases native model memory before the next stage/sample. No training or live Gemma execution is part of the training step.
- [x] Add resumable cache validation using image size/mtime, caption SHA-256, model asset path/size/mtime and target dimensions; `--force` rebuilds entries.
- [ ] Run the dataset preprocessor on the user's local copy of Modal `h3-models/feet_dataset`; verify all records produce matching latent/context cache pairs and record memory/timing.


- [x] Correct the preprocessing input contract: accept the local flat `captioned_feet` staging folder without requiring a not-yet-created `dataset.json`; pair each root-level image with its same-stem UTF-8/BOM-safe `.txt` caption. Retain support for the canonical Modal `dataset.json` + `images/` + `captions/` layout.
- [x] Hardware-run the corrected flat-folder preprocessor on one real `captioned_feet` sample at 768×768: `crossed_legs_feet_001.jpg` produced both latent and Gemma context caches; one sample processed, 52.5 s total. Full-folder processing and verification of all cache pairs remain pending.

## 768x768 still-image training and 20-image preprocessing — 2026-12-19

- [x] Hardware-validate the real 768x768 cached latent `[1,128,1,24,24]` and real cached Gemma/video context `[1,1024,4096]` through `scripts/validate_image_training_step.py` on block 0. Two optimizer steps completed with finite losses (4.14444, 2.56861); all 24/24 LoRA parameter tensors updated across 229,504 trainable parameters. The run processed 576 image tokens, with peak CUDA allocation 696,117,248 bytes, reserved VRAM 899,678,208 bytes, RSS 1,365,344,256 bytes and elapsed time 24.0485 s. This validates one real 768x768 image training step on one transformer block; it does not validate all 48 blocks at this resolution.
- [x] Hardware-run the flat-folder preprocessor with `--limit 20` at 768x768. Final result: 20 records selected, 19 newly processed and 1 skipped as current cache; 20 total records therefore had current latent/context cache pairs according to the script's cache validator. The run used real VAE latent export and real Gemma 49-layer capture plus aggregate projection and all eight streamed video connector blocks. The final Gemma context was finite CPU FP32 `[1,1024,4096]`; Gemma conditioning took 54.845 s for the final newly processed sample. Total elapsed time was 1,008.872 s. No training occurred in this preprocessing run.
- [ ] Verify the selected 20 cache pairs independently and implement dataset batching plus gradient accumulation. Do not preprocess all remaining source images yet; the first training-loop milestone should use the selected 20-image subset.
## Cached dataset training loop — implementation added

- [x] Add cache-pair preflight validation for latent/context tensors, sidecars, source fingerprints, caption hashes, model fingerprints and target dimensions.
- [x] Add sequential one-image microsteps with configurable gradient accumulation and one optimizer update per accumulated group.
- [x] Add live JSON progress with current loss, rolling mean loss, RAM/VRAM, block reload progress and working-set trim events; append per-microstep history to CSV.
- [x] Hardware-validate the new dataset loop on two cached 768x768 images with `--gradient-accumulation 2 --blocks 0`: two microsteps, one accumulated optimizer update, 229,504 trainable parameters, peak VRAM 696,117,760 bytes allocated / 899,678,208 bytes reserved, RSS 1,413,160,960 bytes, elapsed 24.33 s. Full 48-block dataset execution remains pending.
## Two-image accumulated training — hardware pass — 2026-12-19

- [x] The user ran `scripts/train_image_dataset.py` with 2 cached images, one epoch, gradient accumulation 2 and block 0. Result: 2 microsteps, exactly 1 optimizer update, 229,504 trainable parameters, trim interval 7 (0 trims expected for one block), peak CUDA allocation 696,117,760 bytes, reserved 899,678,208 bytes, RSS 1,413,160,960 bytes, elapsed 24.33 s. The run completed with `status=ok` and wrote `training_runs/loss_history.csv`.
- [ ] Hardware-validate the same two-image accumulated training path with all 48 video blocks streamed at the real 768x768 / 576-token geometry. This is the next integration test; keep dataset limit 2 and accumulation 2.\n\n## Optimizer-boundary training checkpoints — implementation\n\n- [x] Add atomic `latest.pt` checkpoints after every successful AdamW optimizer update in `scripts/train_image_dataset.py`, including CPU LoRA master tensors, AdamW state, epoch/next-group cursor, shuffled sample order, microstep/update counters, rolling-loss window, Python RNG, Torch CPU RNG and all CUDA RNG states.\n- [x] Add `--resume` and `--checkpoint`; resume validates the dataset/model/training configuration before restoring weights, optimizer and RNG state. The default checkpoint is `training_runs/checkpoints/latest.pt`.\n- [x] Add strict LoRA bank state save/load validation in `StreamingVideoLoRABank`. Checkpoint writes use a temporary file and `os.replace` so an interrupted write does not replace the previous valid checkpoint.\n- [ ] Run a short hardware test that saves after an optimizer update, resumes from that checkpoint, and confirms counters/optimizer state continue correctly.\n- [ ] This code change does not affect a training process that imported the previous script before the change; the currently running process will not gain checkpointing retroactively.\n

## SafeTensors adapter export — implementation

- [x] Export the trained video-only LoRA after every optimizer update as a distinct numbered snapshot (`adapter_001.safetensors`, `adapter_002.safetensors`, etc.), using the exact key names consumed by `pipelines/runtime/lora.py` in `ziyaad30/lite_video`: `diffusion_model.transformer_blocks.<block>.<attn1|attn2|ff>...lora_A/B.weight` plus `.alpha` tensors.
- [x] Keep the separate atomic PyTorch `training_state.pt` for AdamW/RNG/resume state; do not use it as an inference adapter.
- [x] Fail export if any trainable LoRA factor cannot be mapped, preventing a silently incomplete adapter.
- [ ] Hardware-validate SafeTensors export and open it with the reusable inference `LoRAStore` to verify discovered targets and projection parity.

- [x] Include the optional video text-cross-attention gate projection (`attn2.to_gate_logits`) in the inference-compatible export mapping and correct the final JSON result formatting.


## Automatic full-model block selection — 2026-12-19

- [x] Change `scripts/train_image_dataset.py` so `--blocks` defaults to all 48 Sulphur 2 video transformer blocks (`0` through `47`). Full-model training no longer requires manually listing block IDs.
- [ ] Hardware-validate full 48-block training. An explicit `--blocks` argument remains available only for deliberate partial-block tests.


## Numbered inference adapter snapshots — 2026-12-19

- [x] Change the dataset trainer to write a new inference-compatible SafeTensors snapshot after every successful optimizer update: `adapter_001.safetensors`, `adapter_002.safetensors`, and so on, instead of replacing one `adapter.safetensors` file.
- [x] Preserve earlier snapshots: select the optimizer-update number when available and advance past any existing filename rather than overwrite it. This also avoids collisions when a new run uses the same checkpoint directory.
- [x] Keep the resumable optimizer/RNG state separate in `training_state.pt`; `--adapter` now acts as the filename prefix/path, defaulting to `training_runs/checkpoints/adapter.safetensors`.
- [ ] Hardware-validate that multiple optimizer updates create distinct numbered files and that each can be loaded by the independent inference adapter checker.


## Paired numbered adapter/checkpoint snapshots — implementation

- [x] Save each optimizer update as a matching pair under `training_runs/adapters/` and `training_runs/checkpoints/`, e.g. `adapter_017.safetensors` and `training_state_017.pt`.
- [x] Keep the adapter and resumable training state separate; both filenames share one collision-safe snapshot index.
- [x] Never overwrite an existing adapter or checkpoint. When resuming an older checkpoint while later snapshots already exist, continue at the next unused paired index.
- [x] Allow resuming a checkpoint with an expanded dataset, provided every image recorded in that checkpoint is still present. New images can sort anywhere in the dataset; the old shuffle order/cursor is discarded and a fresh order is generated for the expanded set. LoRA weights, AdamW state, optimizer counters and RNG state are restored.
- [x] Preserve compatibility with the previous format-version-1 checkpoint configuration.
- [ ] Hardware-validate two or more paired snapshots, resume from a selected numbered checkpoint, and confirm the next pair uses the same new index without overwriting prior files.
- [ ] Hardware-validate resume after adding images and confirm the expanded dataset is accepted while changed model/training settings and removed old images are rejected.


## Legacy checkpoint resume and snapshot collision fix
- [x] Keep format-version-1 `training_state.pt` checkpoints readable by the paired-snapshot trainer when the original dataset and training/model configuration match.
- [x] Fix the paired snapshot index scan so it increments past occupied adapter/checkpoint numbers instead of retrying the same occupied filename.
- [ ] Hardware-validate resuming the user's existing `training_state.pt`, then confirm the next adapter/checkpoint pair is written without overwriting existing files.


## Initial 10-image top-view feet LoRA proof-of-concept — 2026-12-19

- [x] Record the user's immediate experiment goal: use a small, controlled set of **10 top-view feet images** to check whether the still-image LoRA training pipeline learns the intended feet appearance at all. This is an initial proof-of-concept, not the final/expanded feet dataset and not a claim of finished LoRA quality.
- [ ] Keep this experiment scoped to those 10 top-view images. Before interpreting a run, verify the trainer actually selected those exact 10 records; `train_image_dataset.py` defaults to `--limit 20`, so omitting `--limit` does not itself guarantee a ten-image selection if more than 10 records are present.
- [ ] Evaluate the resulting adapter in generation against the base model. Judge whether the top-view feet characteristics are learned and remain natural; do not use training loss alone as proof that the LoRA works.
- **User's current training command (preserve exactly; do not silently add or change options):**
  `python scripts/train_image_dataset.py --dataset-root "C:\\Users\\User\\PycharmProjects\\anotherVideo\\captioned_feet" --epochs 5 --gradient-accumulation 2`
- The command above uses the trainer defaults for all options not supplied. In particular, the script's default image limit is 20; verify the selected record count in the run output against the intended 10-image test set.


## Tkinter GUI editing and memory reporting follow-up — 2026-12-19

- [x] Add Windows right-click Cut/Copy/Paste/Select all menus to all editable GUI path/settings fields.
- [x] Add right-click Copy/Select all to the read-only live event log, plus Ctrl+A selection support.
- [x] Rename the RAM metric to "TRAINER PROCESS RSS": it reports the child trainer's RSS from its own process, not combined GUI + trainer memory or total system RAM.
- [ ] Later investigate the higher observed memory footprint when launched from the GUI. Compare the GUI parent and trainer child process RSS separately against the command-line run, and verify whether the trim events reflect only the trainer child's working set.


- [x] Add a dedicated preprocessing tab to the Tkinter GUI, reusing the existing CLI preprocessor.
- [ ] Run and validate preprocessing-tab controls and subprocess lifecycle in the user's Windows CUDA environment.


## GUI loss history and notebook styling — implementation
- [x] Load the selected loss CSV when the GUI opens and draw its existing loss history immediately.
- [x] Refresh the graph when the selected CSV changes or the file is appended during training; retain the latest loss and rolling-loss values across GUI restarts.
- [x] Restyle the ttk notebook with dark tab surfaces, high-contrast labels, and no bright outer border.
- [ ] Verify the appearance and live CSV refresh in the user's Windows Tkinter environment.


## Desktop GUI dataset-path persistence — 2026-12-19
- [x] Persist the Training tab's selected dataset folder across Tkinter GUI restarts.
- [x] Persist the Preprocessing tab's source dataset folder independently, without changing its existing default on first launch.
- [x] Store settings locally in the Windows user's `%APPDATA%\\SulphurLoRATrainer\\gui_settings.json` (or the standard per-user config directory on non-Windows systems); do not use a web server, browser storage, or repository-relative settings.
- [x] Save edits immediately through Tkinter variable traces and write atomically so an interrupted write does not leave a partially written settings file.


## Forward-to-backward working-set trim — 2026-12-19
- [x] Add an explicit process working-set trim after forward loss calculation and immediately before backward checkpoint recomputation.
- [x] Keep the existing seven-block trim cadence independently within forward and backward passes.
- [x] Emit the boundary trim through the existing machine-readable trim event and identify it as `forward_to_backward`.
- [x] Label the boundary trim distinctly in the Tkinter event log.
- [ ] Hardware-validate the boundary trim on the user's Windows machine; compare its RSS release and backward-pass duration with the previous run.


## Tkinter preprocessing error visibility — 2026-12-19
- [x] Preserve structured preprocessing error payloads from the CLI preprocessor in the GUI.
- [x] Show a native error dialog when preprocessing exits unsuccessfully, including the specific missing/empty caption path when available.
- [x] Keep the GUI status as Failed instead of replacing it with a generic exit-code message.
- [x] Retain the last subprocess output lines as a fallback when a child process fails without emitting structured JSON.
- [x] Distinguish a user-requested stop from an unexpected preprocessing failure.
- [ ] Verify the dialog and status behaviour in the user's Windows Tkinter environment with a deliberately missing caption file.


## Flask trainer web interface — 2026-12-19
- [x] Add `web_train_app.py` as the new primary local web interface; retain `beta_train_gui.py` as the desktop fallback.
- [x] Keep training and preprocessing in their existing independent child scripts; do not modify the training algorithm or cache pipeline.
- [x] Preserve the existing training controls: dataset, epochs, accumulation, image limit, dimensions, rank, learning rate, trim interval, seed, checkpoint, adapter, loss CSV and opt-in resume.
- [x] Preserve preprocessing controls: source dataset, cache directories, model assets, dimensions, image limit, Gemma GPU layers and force rebuild.
- [x] Add live subprocess output, block/sample progress, loss, trainer-process RSS, CUDA allocated/reserved memory, stop control and clear structured/nonzero-exit error reporting.
- [x] Suppress routine Werkzeug request logs; run without Flask debug mode or the reloader.
- [x] Persist web settings under the user's per-user application configuration directory, separate from the repository.
- [ ] Install Flask in the active Windows environment and launch `python web_train_app.py`; verify the page loads and the UI remains uncluttered at the user's desktop resolution.
- [ ] Run a deliberate preprocessing validation failure (e.g. a missing caption) and verify the browser displays the actual structured error and remains in Failed state.
- [ ] Verify training start/stop, live progress and memory metrics in the browser; no hardware/runtime validation is claimed by this source change.


## Flask live loss chart — implementation
- [x] Add a `/api/loss-history` endpoint that reads the configured Loss CSV and returns the latest 500 valid samples.
- [x] Add a responsive live chart to the web UI showing per-image loss and the rolling average over 10 samples; refresh it while training and load existing CSV history on page open.
- [ ] Verify chart rendering and live CSV refresh in the user's Windows browser during a real training run.

- [x] Preserve the active training image filename while block-level progress events update the current operation; verify on Windows during the next training run.


## Backward-pass working-set trim progress display
- [x] Handle `working_set_trim` as an activity/log event only in the Flask progress parser; it remains visible in the activity log.
- [x] Preserve the current progress stage, percentage, completed/total counts, and active sample when a trim event arrives.
- [ ] Confirm in the Windows browser that the progress bar remains continuous before, during, and after backward-pass trims.
- Scope preserved: no changes to the trim operation, actual trim cadence, or training behavior.


## Training-state checkpoint retention
- [x] Add configurable **Keep last N training states**, default **3**, to the Flask training interface and pass it to the CLI trainer.
- [x] After each successful atomic checkpoint save, retain the newest N numbered resume-state checkpoints for the configured checkpoint filename/prefix, using numeric snapshot ordering.
- [x] Support a user-renamed resume checkpoint: when resuming an unnumbered renamed `.pt` file, treat that exact selected file as the seed of its new numbered filename series.
- [x] Delete only matching resume-state `.pt` files in that checkpoint series; never touch inference adapter `.safetensors` snapshots or unrelated `.pt` files.
- [x] Run retention only after `torch.save` and atomic `os.replace` complete successfully; a failed save cannot trigger cleanup.
- [ ] Validate retention ordering, renamed-checkpoint resume, and custom limits on Windows; confirm the default retains three states.


## Flask Run metrics — Batch-1 equivalent
- [x] Replace the redundant Process ID card in Run metrics with **Batch-1 equivalent**, displaying the cumulative `micro_step` count (one processed image microstep equals one batch-size-1 equivalent step). Process ID remains in Live activity.
- [ ] Verify the metric updates during a Windows browser training run and resumes from the restored microstep counter.

## Inference adapter snapshot retention
- [x] Add independent numbered .safetensors retention to the dataset trainer; default is 10 newest adapters.
- [x] Expose Keep last N inference adapters in the Flask training UI, independently from the existing 3-state .pt retention.
- [x] Run adapter cleanup only after a successful adapter export; match only the configured adapter prefix and numeric snapshot suffix.
- [ ] Validate adapter retention ordering, custom limits, and isolation from unrelated files on Windows.


## Modal-aligned attention LoRA target set
- [x] Keep self-attention and cross-attention gate projections active with frozen GGUF weights, but remove their trainable LoRA adapters.
- [x] Exclude gate adapters from streamed LoRA parameter collection and validation optimizers.
- [x] Update real-GGUF attention/block validation runners to expect frozen gates while preserving gate forward calculations.
- [ ] Run the self-attention, cross-attention, composed attention-prefix and complete video-block validation runners on the GTX 1650; confirm parity, finite input/LoRA gradients, and that no gate LoRA parameters are optimized.
- [ ] Compare training-step duration and peak RAM/VRAM before and after the gate change; record measured speedup (if any).

## Optional legacy gate-checkpoint migration — implementation
- [x] Add an explicit CLI opt-in for resuming pre-frozen-gate checkpoints.
- [x] Validate the legacy bank layout, remove only self/cross-attention gate A/B factors, and remove their corresponding AdamW parameter IDs/state while preserving all other training state.
- [x] Add a focused synthetic CPU migration runner for parameter ordering, tensor preservation and AdamW-state alignment. Run it before hardware validation.
- [ ] Run a real saved-checkpoint migration/resume test on the GTX 1650 before relying on it for the user's six-hour run.

- [x] Expose the optional legacy gate-checkpoint migration flag in the Flask training interface; it is only passed when resume is selected.

- [x] Fix `UnboundLocalError` in the resumed-checkpoint event: copy migration metadata before deleting the loaded checkpoint object, then log the copied values.
