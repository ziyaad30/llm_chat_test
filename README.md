# Qwen Prompting Studio

A local Flask chat interface for your existing Qwen3-VL GGUF model and custom llama-cpp-python build.

## Features
- Chat interface with multiple conversations, rename and delete.
- SQLite persistence.
- Configurable retention: the latest N user/assistant exchanges are retained. Older database rows and their uploaded images are actually deleted after a successful assistant reply.
- Uploaded image originals are stored byte-for-byte. Images larger than QWEN_MAX_IMAGE_SIDE are downscaled in memory with Scalerack Lanczos before being sent to Qwen; the stored original and chat thumbnail remain unchanged.
- One model instance remains loaded until the Flask process exits. Inference is serialized.
- Prompt tutor behaviour for prompt structure, camera movement, subject motion and iterative improvement.

## Install and run
Use the Python environment where your existing custom llama-cpp-python build and Qwen25VLChatHandler already work.

    python -m pip install -r requirements.txt
    python app.py

Open http://127.0.0.1:5000

Do not reinstall or replace your working llama-cpp-python build. requirements.txt is provided for reference; install Flask separately if needed.

## Defaults
- Model: Qwen3-VL-4B-Instruct-Uncensored-abliterated.Q8_0.gguf
- mmproj: mmproj-Qwen3VL-4B-Instruct-F16.gguf
- Handler: Qwen25VLChatHandler (no fallback)
- GPU layers: 15
- Context: 4096
- Batch: 1024
- History: 20 exchanges

The default model paths are the local Windows paths from the existing setup. Override them with QWEN_MODEL_PATH and QWEN_MMPROJ_PATH if required.

## Configuration
QWEN_MODEL_PATH, QWEN_MMPROJ_PATH, QWEN_GPU_LAYERS, QWEN_CONTEXT, QWEN_BATCH, QWEN_MAX_TOKENS, QWEN_TEMPERATURE, QWEN_TOP_P, QWEN_IMAGE_SCALE (default 0.60, meaning 60% of original width and height), MAX_HISTORY_TURNS, MAX_UPLOAD_MB and PORT can be set as environment variables.

For example in Windows CMD:

    set MAX_HISTORY_TURNS=20
    set QWEN_MODEL_PATH=D:\models\Qwen3VL-4B-Instruct-Q4_K_M.gguf
    set QWEN_MMPROJ_PATH=D:\models\mmproj-Qwen3VL-4B-Instruct-F16.gguf
    python app.py

## History policy
MAX_HISTORY_TURNS=20 retains twenty user messages and their twenty assistant replies per conversation (40 rows). Before each model request, the app also estimates text-token usage and drops the oldest complete exchanges from the active prompt when needed, reserving context space for the answer and image processing. This active-prompt trimming does not change the saved history limit. When a new user message arrives, the database is pruned to the latest N user turns before the prompt is built; older rows and their image files are deleted. Conversations are independent; messages from another conversation are never sent to the model.

## Image policy
PNG, JPEG, WebP and BMP are accepted. The upload is saved unchanged. Scalerack's Lanczos resampler creates an in-memory PNG at 60% of the original width and height before sending it to Qwen. Set QWEN_IMAGE_SCALE to change the scale (for example, 0.60 for 60%, or 1.0 to disable resizing). The original file is never overwritten; chat history and image previews continue to use the original upload.

## Local security
The server binds to 127.0.0.1. Chat database and image uploads are stored under data/, which is excluded from Git.


## Live response streaming

Assistant responses stream from Flask to the browser as newline-delimited JSON events. Generated text appears incrementally for both new messages and Edit & regenerate. Completed assistant responses are saved to SQLite, and the Stop button cancels generation while preserving any partial response already generated.
