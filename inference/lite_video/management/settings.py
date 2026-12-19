"""Local model paths for this development checkout.

Edit these values when model files move. Model weights are not stored in Git.
"""
from importlib import import_module
from pathlib import Path

MODEL_ROOT = Path(r"C:\Users\User\PycharmProjects\pythonProject\models")

# Gemma runtime settings. Keep encoder tuning centralized here.
GEMMA_N_BATCH = 512
GEMMA_N_CTX = 1024
GEMMA_N_GPU_LAYERS = 15

# Text encoder and LTX-2.3 conditioning assets.
GEMMA_GGUF = MODEL_ROOT / "clip" / "gemma-3-12b-it-Q3_K_S.gguf"
CONNECTOR_PROJECTION = MODEL_ROOT / "clip" / "ltx-2.3-22b-distilled_embeddings_connectors.safetensors"

# Sulphur 2 distilled transformer for this isolated development branch.
LTX_GGUF = MODEL_ROOT / "diffusion_models" / "sulphur-2-distilled-Q4_K_M.gguf"

# Optional machine-local model overrides. Keep local_settings.py out of Git.
LORA = None

try:
    _local_settings = import_module(f"{__package__}.local_settings")
except ModuleNotFoundError as exc:
    if exc.name != f"{__package__}.local_settings":
        raise
else:
    LORA = getattr(_local_settings, "LORA", LORA)
    LTX_GGUF = getattr(_local_settings, "LTX_GGUF", LTX_GGUF)

# VAEs: retained from the current branch until Sulphur 2 compatibility is established.
VIDEO_VAE = MODEL_ROOT / "vae" / "ltx-2.3-22b-distilled_video_vae.safetensors"
AUDIO_VAE = MODEL_ROOT / "vae" / "ltx-2.3-22b-distilled_audio_vae.safetensors"
