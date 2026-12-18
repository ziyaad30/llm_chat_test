from __future__ import annotations

import os
from pathlib import Path

from flask import Flask, jsonify, render_template

# Read README.md, TODO.md and dev_notes.md before changing this project.
ROOT = Path(__file__).resolve().parent
MODEL_PATH = Path(os.getenv(
    "SULPHUR_GGUF",
    ROOT / "models" / "diffusion_models" / "sulphur-2-distilled-Q4_K_M.gguf",
))
GEMMA_PATH = Path(os.getenv(
    "GEMMA_GGUF",
    ROOT / "models" / "clip" / "gemma-3-12b-it-Q3_K_S.gguf",
))
CONNECTOR_PATH = Path(os.getenv(
    "LTX_CONNECTOR",
    ROOT / "models" / "clip" / "ltx-2.3-22b-distilled_embeddings_connectors.safetensors",
))

app = Flask(__name__)


@app.get("/")
def index():
    return render_template(
        "index.html",
        model_path=str(MODEL_PATH),
        gemma_path=str(GEMMA_PATH),
        connector_path=str(CONNECTOR_PATH),
    )


@app.get("/api/status")
def status():
    return jsonify({
        "project": "Sulphur 2 LoRA Trainer",
        "stage": "prototype",
        "training_available": False,
        "assets": {
            "transformer_gguf": {"path": str(MODEL_PATH), "exists": MODEL_PATH.is_file()},
            "gemma_gguf": {"path": str(GEMMA_PATH), "exists": GEMMA_PATH.is_file()},
            "connector": {"path": str(CONNECTOR_PATH), "exists": CONNECTOR_PATH.is_file()},
        },
        "cuda_available": _cuda_available(),
    })


def _cuda_available() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


if __name__ == "__main__":
    print("Sulphur 2 LoRA Trainer · development scaffold")
    print("Training is disabled until the GGUF backward prototype is validated.")
    app.run(host="127.0.0.1", port=int(os.getenv("PORT", "5000")), debug=False)
