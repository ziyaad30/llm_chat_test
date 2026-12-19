# Sulphur 2/LTX-2.3 LoRA Trainer using GGUF checkpoint

A practical guide to preparing your image collection, preparing it for training, and training your own LoRA.

This guide is written for people who want to use the trainer. It intentionally leaves out development notes and internal implementation details.

## Before you begin

You need:

- Windows with the trainer repository downloaded.
- The Python environment already used to run this project.
- The Sulphur 2 and LTX-2.3 model files configured on your computer.
- A collection of images, each with its own matching caption file.

Open a terminal in the repository folder before running the commands below. The examples use PowerShell.

## 1. Prepare your image collection

Put all your training images and their matching caption files in the same dataset folder. Every image must have a separate plain-text caption file with the same filename, changing only the extension. For example, if an image is named `sample image.jpg`, its caption file must be named `sample image.txt`.

Supported image formats are JPG, JPEG, PNG and WEBP.

Each caption file should describe the image it belongs to. Save captions as plain text in UTF-8. Keep the trigger word consistent throughout the collection. In the examples below, `ExampleToken` is used as a placeholder trigger word. Replace it with your own trigger word.

For example, the caption for a close-up photograph showing both soles from above, with the toes naturally relaxed, could be:

> ExampleToken, close-up view of both soles from above, toes naturally relaxed, realistic skin texture.

Describe what is actually visible in each image. Include useful differences such as the camera view, foot position and toe position. Avoid copying one caption across images that show noticeably different views.

You can also use the original folder layout if your dataset already has a `dataset.json` file with separate `images/` and `captions/` folders. For a new local collection, the simple matching image-and-text-file layout above is easiest.

## 2. Prepare the images for training

The preparation step reads each image and its caption and creates the files needed for training. You only need to do this again when you add images, change captions, or change the preparation settings.

Run this from the repository folder:

```powershell
python scripts/preprocess_image_dataset.py --dataset-root "C:\\path\\to\\your\\dataset"
```

Replace the example folder path with the location of your own image collection.

The default image size is 768 × 768. The width and height must be multiples of 32. To choose a different size, pass both options, for example:

```powershell
python scripts/preprocess_image_dataset.py --dataset-root "C:\\path\\to\\your\\dataset" --width 768 --height 768
```

The script checks whether each image is already prepared. If its image, caption and settings have not changed, it reuses the existing prepared files. You do not need to prepare unchanged images again.

To rebuild all prepared files, add `--force`:

```powershell
python scripts/preprocess_image_dataset.py --dataset-root "C:\\path\\to\\your\\dataset" --force
```

Wait for the command to finish successfully before starting training. If it reports an error, resolve that first.

## 3. Start training

You can also launch the beta dark-mode desktop interface from the repository root:

```powershell
python beta_train_gui.py
```

Select the dataset, set any positive **Total epochs** value, choose the exact checkpoint path, and enter an adapter filename/prefix such as `training_runs/adapters/feet_lora.safetensors`. The trainer generates numbered snapshots (`feet_lora_001.safetensors`, etc.) paired with numbered checkpoints. Enable **Resume from exact checkpoint path** to resume from that file. On resume, the epoch field is the final target epoch, not an additional-epochs count. The GUI displays per-block forward/backward progress, current image, loss, checkpoint events and RAM/VRAM usage. It launches the existing CLI trainer as a separate process; command-line training remains supported.



Once preparation has completed, start training with:

```powershell
python scripts/train_image_dataset.py --dataset-root "C:\\path\\to\\your\\dataset" --limit 40 --epochs 5 --gradient-accumulation 2
```

Change the folder path and image limit to match your collection.

### What the options mean

- `--limit 40`: use up to 40 images from the folder. The training script defaults to 20 if you leave this option out.
- `--epochs 5`: go through the selected images five times.
- `--gradient-accumulation 2`: combine two image passes before making each training update.

For example, with 40 images, 5 epochs and accumulation set to 2, the run processes 200 image passes and makes 100 training updates.

The trainer uses all 48 model blocks by default. You do not need to add a block-selection option for normal training.

## 4. Follow the training progress

The terminal displays progress as images are processed and training updates finish. A loss-history file is also written to:

```text
training_runs/loss_history.csv
```

The trainer saves a new adapter after every completed training update. The files are numbered so you can compare earlier and later results:

```text
training_runs/checkpoints/
    adapter_001.safetensors
    adapter_002.safetensors
    adapter_003.safetensors
    ...
```

It also saves a separate training checkpoint after each completed update. This is used to continue an interrupted run.

## 5. Continue an interrupted run

If training stops and you want to continue the same run, use the same dataset and the same training settings, and add `--resume`:

```powershell
python scripts/train_image_dataset.py --dataset-root "C:\\path\\to\\your\\dataset" --limit 40 --epochs 5 --gradient-accumulation 2 --resume
```

Resume continues from the most recent saved update. Keep the selected images and training settings the same as the original run.

**Important:** If you add or remove images, or change the training settings, do not resume the old run. Start a new run instead. The previous adapter files remain available for comparison.

For a new run using a changed dataset, use separate output names so its history and checkpoint are kept apart:

```powershell
python scripts/train_image_dataset.py --dataset-root "C:\\path\\to\\your\\dataset" --limit 50 --epochs 5 --gradient-accumulation 2 --loss-log "training_runs\\expanded_loss_history.csv" --checkpoint "training_runs\\checkpoints\\expanded_training_state.pt" --adapter "training_runs\\checkpoints\\expanded_adapter.safetensors"
```

## 6. Test your adapter

Use one of the numbered `.safetensors` adapter files with your compatible Sulphur 2 generation workflow.

Compare a few checkpoints against the base model and against one another. Check whether the feature you are training for appears more reliably, while keeping the rest of the image natural. Do not choose a checkpoint based on its loss value alone; generated results are the practical test.

## Tips for a good dataset

- Include a useful range of camera views and angles.
- Include meaningful differences in pose and positioning.
- Use clear, realistic images.
- Make every caption match its own image.
- Avoid filling the collection with near-identical images.
- Keep a copy of your original images and captions unchanged.

---

For development notes and project internals, see [TODO.md](TODO.md) and [dev_notes.md](dev_notes.md). Those files are not required for normal trainer use.
