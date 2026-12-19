"""Reference-image preprocessing shared by the standalone I2V pipeline."""
from __future__ import annotations
import math
from pathlib import Path
import numpy as np
import torch
from PIL import Image

def cover_dimensions(source_width: int, source_height: int, target_width: int, target_height: int) -> tuple[int, int]:
    if source_width <= 0 or source_height <= 0:
        raise ValueError("Source image dimensions must be positive.")
    if source_width * target_height >= source_height * target_width:
        return math.ceil(source_width * target_height / source_height), target_height
    return target_width, math.ceil(source_height * target_width / source_width)

def preprocess_reference_image(image_path: Path, target_width: int, target_height: int):
    with Image.open(image_path) as opened:
        original = opened.convert("RGB")
    original_size = original.size
    resized_width, resized_height = cover_dimensions(
        original.width, original.height, target_width, target_height
    )
    import scalerack
    resized = scalerack.magic_kernel_sharp(
        original, width=resized_width, height=resized_height, version=2021
    )
    if not isinstance(resized, Image.Image):
        raise TypeError("Scalerack magic_kernel_sharp did not return a Pillow image.")
    resized = resized.convert("RGB")
    if resized.width < target_width or resized.height < target_height:
        raise RuntimeError("Scalerack result does not cover target dimensions.")
    left = (resized.width - target_width) // 2
    top = (resized.height - target_height) // 2
    cropped = resized.crop((left, top, left + target_width, top + target_height))
    if cropped.size != (target_width, target_height):
        raise RuntimeError("Center crop has unexpected dimensions.")
    pixels_np = np.asarray(cropped, dtype=np.float32) / 255.0
    pixels = torch.from_numpy(pixels_np.copy()).unsqueeze(0)
    return original_size, resized.size, cropped.size, pixels
