from __future__ import annotations

import os
import unittest
from pathlib import Path

import torch

from trainer.gguf import GGUFLinearStore


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GGUF = ROOT / "models" / "diffusion_models" / "sulphur-2-distilled-Q4_K_M.gguf"
DOCUMENTED_LOCAL_GGUF = Path(
    r"C:\Users\User\PycharmProjects\pythonProject\models\diffusion_models\sulphur-2-distilled-Q4_K_M.gguf"
)
if os.environ.get("SULPHUR_GGUF"):
    GGUF_PATH = Path(os.environ["SULPHUR_GGUF"])
elif DEFAULT_GGUF.is_file():
    GGUF_PATH = DEFAULT_GGUF
else:
    GGUF_PATH = DOCUMENTED_LOCAL_GGUF

TARGET = "transformer_blocks.0.attn1.to_q.weight"


class RealGGUFTests(unittest.TestCase):
    @unittest.skipUnless(GGUF_PATH.is_file(), f"Sulphur 2 GGUF not found: {GGUF_PATH}")
    def test_real_sulphur_attention_projection_metadata_and_dequantization(self):
        with GGUFLinearStore(GGUF_PATH) as store:
            source = store.tensor(TARGET)
            self.assertEqual(len(source.shape), 2)
            self.assertEqual(source.shape, (4096, 4096))
            self.assertGreater(source.n_elements, 0)
            self.assertTrue(source.quantization)
            dense = source.dequantize("cpu")
            self.assertEqual(tuple(dense.shape), source.shape)
            self.assertEqual(dense.dtype, torch.float32)
            self.assertTrue(torch.isfinite(dense).all().item())
            self.assertGreater(float(dense.abs().max()), 0.0)
            bias = source.dequantize_bias("cpu")
            self.assertIsNotNone(bias, "attention projection bias must be loaded")
            self.assertEqual(tuple(bias.shape), (source.shape[0],))
            self.assertTrue(torch.isfinite(bias).all().item())

            layer = source.lora_layer(rank=2, alpha=2.0,
                                      compute_dtype=torch.float32)
            x = torch.randn((1, source.shape[1]), dtype=torch.float32,
                            requires_grad=True)
            output = layer(x)
            reference = torch.nn.functional.linear(x, dense, bias)
            torch.testing.assert_close(output, reference, rtol=1e-5, atol=1e-5)
            del reference, bias, dense
            output.square().mean().backward()
            self.assertIsNotNone(x.grad)
            self.assertTrue(torch.isfinite(x.grad).all().item())
            self.assertIsNotNone(layer.lora_A.weight.grad)
            self.assertIsNotNone(layer.lora_B.weight.grad)
            self.assertTrue(torch.isfinite(layer.lora_A.weight.grad).all().item())
            self.assertTrue(torch.isfinite(layer.lora_B.weight.grad).all().item())
            del output, x, layer, source


if __name__ == "__main__":
    unittest.main()
