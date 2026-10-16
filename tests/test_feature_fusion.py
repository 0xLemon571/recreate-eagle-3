import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.models.feature_fusion import FeatureFusion  # noqa: E402

H, B, T = 16, 2, 5


def feats(n=3, dtype=torch.float32):
    return [torch.randn(B, T, H, dtype=dtype) for _ in range(n)]


class TestFeatureFusion(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.fusion = FeatureFusion(H)

    def test_output_shape(self):
        self.assertEqual(self.fusion(feats()).shape, (B, T, H))

    def test_vicuna_13b_dimensions(self):
        with torch.device("meta"):  # no 300 MB allocation
            fc = FeatureFusion(5120).fc
        self.assertEqual(tuple(fc.weight.shape), (5120, 3 * 5120))

    def test_no_bias_and_float32(self):
        self.assertIsNone(self.fusion.fc.bias)
        self.assertEqual(self.fusion.fc.weight.dtype, torch.float32)

    def test_concatenation_order_low_mid_high(self):
        # fc(cat[low, mid, high]) must equal the sum of each layer times its own weight block
        low, mid, high = feats()
        W = self.fusion.fc.weight
        expected = sum(h @ W[:, i * H:(i + 1) * H].T for i, h in enumerate([low, mid, high]))
        torch.testing.assert_close(self.fusion([low, mid, high]), expected)

    def test_input_order_matters(self):
        low, mid, high = feats()
        self.assertFalse(torch.allclose(self.fusion([low, mid, high]), self.fusion([high, mid, low])))

    def test_bfloat16_input_gives_float32_output(self):
        out = self.fusion(feats(dtype=torch.bfloat16))
        self.assertEqual(out.dtype, torch.float32)

    def test_positions_are_independent(self):
        x = feats()
        base = self.fusion(x)
        x[1][:, 2] += 1.0  # perturb one position of one layer
        out = self.fusion(x)
        keep = [t for t in range(T) if t != 2]
        torch.testing.assert_close(out[:, keep], base[:, keep])
        self.assertFalse(torch.allclose(out[:, 2], base[:, 2]))

    def test_gradient_reaches_every_layer_input_and_weight(self):
        x = [t.requires_grad_() for t in feats()]
        self.fusion(x).sum().backward()
        self.assertTrue(all(t.grad is not None and t.grad.abs().sum() > 0 for t in x))
        self.assertGreater(self.fusion.fc.weight.grad.abs().sum().item(), 0)

    def test_wrong_number_of_layers_raises(self):
        with self.assertRaises(RuntimeError):
            self.fusion(feats(n=2))


if __name__ == "__main__":
    unittest.main()
