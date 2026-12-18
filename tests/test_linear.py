import unittest

import torch
import torch.nn.functional as F

from trainer.linear import FrozenGGUFLinearFn, GGUFLoraLinear


def fake_dequant(qweight, qtype, shape, device):
    # Test-only stand-in: qweight contains a dense FP32 reference matrix.
    return qweight.reshape(shape).to(device=device, dtype=torch.float32)


class FrozenLinearTests(unittest.TestCase):
    def test_frozen_linear_forward_and_input_gradient(self):
        torch.manual_seed(7)
        out_features, in_features = 5, 3
        weight = torch.randn(out_features, in_features, dtype=torch.float32)
        qweight = weight.flatten().clone()
        x = torch.randn(2, in_features, dtype=torch.float32, requires_grad=True)

        actual = FrozenGGUFLinearFn.apply(
            x, qweight, None, "TEST_FP32", (out_features, in_features),
            fake_dequant, torch.float32,
        )
        expected = F.linear(x, weight)
        torch.testing.assert_close(actual, expected)

        grad = torch.randn_like(actual)
        actual_grad = torch.autograd.grad(actual, x, grad_outputs=grad)[0]
        expected_grad = torch.autograd.grad(expected, x, grad_outputs=grad)[0]
        torch.testing.assert_close(actual_grad, expected_grad)

    def test_lora_parameters_receive_gradients_base_does_not(self):
        torch.manual_seed(11)
        weight = torch.randn(4, 6, dtype=torch.float32)
        layer = GGUFLoraLinear(
            weight.flatten().clone(), "TEST_FP32", (4, 6),
            fake_dequant, rank=2, alpha=2, compute_dtype=torch.float32,
        )
        x = torch.randn(3, 6, dtype=torch.float32, requires_grad=True)
        layer(x).square().mean().backward()

        self.assertIsNotNone(layer.lora_A.weight.grad)
        self.assertIsNotNone(layer.lora_B.weight.grad)
        self.assertIsNone(layer.qweight_cpu.grad)
        self.assertTrue(torch.isfinite(layer.lora_A.weight.grad).all())
        self.assertTrue(torch.isfinite(layer.lora_B.weight.grad).all())


if __name__ == "__main__":
    unittest.main()
