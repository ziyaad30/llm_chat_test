from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from gguf import GGUFReader
from gguf.quants import dequantize


class GGUFLinearSource:
    """A lazy reference to one GGUF linear weight and its optional bias."""

    def __init__(self, reader: GGUFReader, tensor: Any, bias_tensor: Any = None):
        self.reader = reader
        self.name = str(tensor.name)
        self.raw = tensor.data
        self.qtype = tensor.tensor_type
        self.shape = tuple(reversed([int(x) for x in tensor.shape]))
        self.n_elements = int(tensor.n_elements)
        self.bias_tensor = bias_tensor

        expected = 1
        for dimension in self.shape:
            if dimension <= 0:
                raise ValueError(f"Invalid dimension in {self.name}: {self.shape}")
            expected *= dimension
        if expected != self.n_elements:
            raise ValueError(f"GGUF element-count mismatch for {self.name}")
        if bias_tensor is not None:
            bias_count = int(bias_tensor.n_elements)
            if bias_count != self.shape[0]:
                raise ValueError(
                    f"GGUF bias size mismatch for {self.name}: "
                    f"got {bias_count}, expected {self.shape[0]}"
                )

    @property
    def quantization(self) -> str:
        return str(self.qtype.name)

    def dequantize(self, device: torch.device | str = "cpu") -> torch.Tensor:
        return dequantize_gguf_array(
            self.raw, self.qtype, self.shape, torch.device(device)
        )

    def dequantize_bias(self, device: torch.device | str = "cpu"):
        if self.bias_tensor is None:
            return None
        bias_shape = tuple(
            reversed([int(x) for x in self.bias_tensor.shape])
        )
        bias = dequantize_gguf_array(
            self.bias_tensor.data, self.bias_tensor.tensor_type,
            bias_shape, torch.device(device),
        ).reshape(-1)
        if bias.numel() != self.shape[0]:
            raise ValueError(
                f"GGUF bias shape mismatch for {self.name}: "
                f"got {bias.numel()}, expected {self.shape[0]}"
            )
        return bias

    def lora_layer(
        self, rank: int = 16, alpha: float = 16.0,
        compute_dtype: torch.dtype = torch.float16,
        trainable: bool = True,
    ):
        """Build a GGUF projection wrapper without copying the GGUF weight."""
        from trainer.linear import GGUFLoraLinear

        layer = GGUFLoraLinear(
            self.raw, self.qtype, self.shape, dequantize_gguf_array,
            rank=rank, alpha=alpha, bias_cpu=self.dequantize_bias("cpu"),
            compute_dtype=compute_dtype, trainable=trainable,
        )
        # Keep the GGUFReader/mmap owner alive even if the source/store goes away.
        layer._gguf_reader = self.reader
        return layer


class GGUFLinearStore:
    """Owns a GGUFReader and exposes named 2-D linear weights lazily."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(self.path)
        self.reader = GGUFReader(str(self.path), "r")
        self._tensors = {str(t.name): t for t in self.reader.tensors}

    def names(self) -> tuple[str, ...]:
        return tuple(self._tensors)

    def tensor(self, name: str) -> GGUFLinearSource:
        try:
            tensor = self._tensors[name]
        except KeyError as exc:
            raise KeyError(f"GGUF tensor not found: {name}") from exc
        shape = tuple(reversed([int(x) for x in tensor.shape]))
        if len(shape) != 2:
            raise ValueError(f"{name} is not a matrix: {shape}")
        bias_tensor = None
        if name.endswith(".weight"):
            bias_tensor = self._tensors.get(name[:-len(".weight")] + ".bias")
        return GGUFLinearSource(self.reader, tensor, bias_tensor)

    def close(self) -> None:
        # Sources retain the reader, so outstanding mmap views remain valid.
        self._tensors.clear()
        self.reader = None

    def __enter__(self) -> "GGUFLinearStore":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def dequantize_gguf_array(
    raw: np.ndarray,
    qtype: Any,
    shape: tuple[int, ...],
    device: torch.device,
) -> torch.Tensor:
    """Dequantize exactly one selected GGUF tensor, in PyTorch orientation."""
    array = np.asarray(raw)
    if getattr(qtype, "name", None) == "F32":
        dense = np.asarray(array, dtype=np.float32)
    else:
        dense = dequantize(array, qtype)
        dense = np.asarray(dense, dtype=np.float32)

    expected = int(np.prod(shape, dtype=np.int64))
    if dense.size != expected:
        raise ValueError(
            f"Dequantized element count mismatch: got {dense.size}, expected {expected}"
        )
    dense = dense.reshape(shape)
    if not np.isfinite(dense).all():
        raise ValueError("GGUF tensor contains non-finite values")
    if not dense.flags.writeable:
        dense = np.array(dense, copy=True)
    # The dense matrix is created only for this active projection.
    return torch.from_numpy(dense).to(device=device)
