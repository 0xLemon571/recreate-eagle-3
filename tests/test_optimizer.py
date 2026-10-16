import importlib.util
import sys
import unittest
from pathlib import Path
from unittest import mock

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import src.training.train as tr  # noqa: E402
from src.models.draft_model import DraftModel  # noqa: E402
from src.models.feature_fusion import FeatureFusion  # noqa: E402
from test_target_model import make_target, tiny_model_dir  # noqa: E402

HAS_BNB = importlib.util.find_spec("bitsandbytes") is not None
BETAS = (0.9, 0.95)


def state_bytes(opt) -> int:
    return sum(t.numel() * t.element_size() for st in opt.state.values() for t in st.values() if torch.is_tensor(t))


class TestMakeOptimizer(unittest.TestCase):
    def setUp(self):
        self.w = torch.nn.Parameter(torch.randn(5120, 64))      # 327,680 elements: large enough for 8-bit state

    def test_adamw_is_torch_adamw_with_the_given_settings(self):
        opt = tr.make_optimizer("adamw", [self.w], 5e-5, [0.9, 0.95], 0.01)
        self.assertIsInstance(opt, torch.optim.AdamW)
        g = opt.param_groups[0]
        self.assertEqual((g["lr"], g["betas"], g["weight_decay"]), (5e-5, BETAS, 0.01))

    def test_unknown_optimizer_name_raises(self):
        for bad in ("adam", "sgd", "", None):
            with self.assertRaises(ValueError):
                tr.make_optimizer(bad, [self.w], 1e-3, BETAS, 0.0)

    def test_adamw8bit_passes_the_settings_to_bitsandbytes(self):
        with mock.patch("bitsandbytes.optim.AdamW8bit") as cls:
            tr.make_optimizer("adamw8bit", [self.w], 5e-5, [0.9, 0.95], 0.01)
        cls.assert_called_once_with([self.w], lr=5e-5, betas=BETAS, weight_decay=0.01)

    def test_null_optimizer_stops_training_before_anything_is_loaded(self):
        cfg = {"data": {"path": "x", "max_length": 8},
               "train": dict(optimizer=None, lr=1e-3, betas=[0.9, 0.95], grad_clip=0.5, weight_decay=0.0,
                             batch_size=1, epochs=1, seed=0, checkpoint_dir="c", save_every=1)}
        with self.assertRaisesRegex(ValueError, "optimizer"):
            tr.train(cfg)


@unittest.skipUnless(HAS_BNB, "bitsandbytes not installed")
class TestEightBitAdamW(unittest.TestCase):
    def step_once(self, name, n=5120 * 64):
        w = torch.nn.Parameter(torch.randn(n // 64, 64))
        small = torch.nn.Parameter(torch.randn(100))             # below bitsandbytes' 4096-element threshold
        opt = tr.make_optimizer(name, [w, small], 1e-3, BETAS, 0.0)
        (w.square().sum() + small.square().sum()).backward()
        opt.step()
        return opt, w, small

    def test_returns_the_bitsandbytes_optimizer_with_uint8_states_for_large_tensors(self):
        opt, w, small = self.step_once("adamw8bit")
        self.assertEqual(type(opt).__name__, "AdamW8bit")
        self.assertEqual(opt.state[w]["state1"].dtype, torch.uint8)
        self.assertEqual(opt.state[w]["state2"].dtype, torch.uint8)
        self.assertEqual(opt.state[small]["state1"].dtype, torch.float32)   # tiny tensors keep 32-bit state

    def test_optimizer_state_memory_is_at_least_3x_smaller_than_torch_adamw(self):
        full = state_bytes(self.step_once("adamw")[0])
        eight = state_bytes(self.step_once("adamw8bit")[0])
        self.assertLess(eight, full / 3)

    def test_step_updates_the_parameters(self):
        w = torch.nn.Parameter(torch.randn(5120, 64))
        opt = tr.make_optimizer("adamw8bit", [w], 1e-3, BETAS, 0.0)
        before = w.detach().clone()
        w.square().sum().backward()
        opt.step()
        self.assertFalse(torch.equal(before, w.detach()))
        self.assertTrue(torch.isfinite(w).all())

    def test_minimises_a_quadratic_like_adamw(self):
        torch.manual_seed(0)
        target = torch.randn(5120, 64)
        finals = {}
        for name in ("adamw", "adamw8bit"):
            w = torch.nn.Parameter(torch.zeros(5120, 64))
            opt = tr.make_optimizer(name, [w], 1e-2, BETAS, 0.0)
            start = (w - target).square().mean().item()
            for _ in range(200):
                opt.zero_grad()
                (w - target).square().mean().backward()
                opt.step()
            finals[name] = (w - target).square().mean().item() / start
        self.assertLess(finals["adamw"], 0.05)                    # the baseline itself converges
        self.assertLess(finals["adamw8bit"], 1.5 * finals["adamw"])   # quantized states track torch AdamW closely


@unittest.skipUnless(HAS_BNB, "bitsandbytes not installed")
class TestTrainingWithEightBitAdamW(unittest.TestCase):
    def test_draft_training_approaches_the_entropy_floor_and_not_below_it(self):
        torch.manual_seed(0)
        target = make_target(tiny_model_dir())
        V, H, B, T = 100, 64, 2, 9
        ids = torch.randint(0, V, (B, T))
        batch = dict(input_ids=ids, attention_mask=torch.ones(B, T, dtype=torch.long),
                     assistant_mask=torch.ones(B, T, dtype=torch.bool))
        with torch.no_grad():
            pr = F.softmax(target(ids).logits, -1)
            ent = -(pr * pr.clamp_min(1e-30).log()).sum(-1)
        n = 2
        floor = torch.stack([ent[:, k:T - 1].mean() for k in range(1, n + 1)]).mean().item()   # all positions are assistant

        fusion, draft = FeatureFusion(H), DraftModel(target)
        params = list(fusion.parameters()) + list(draft.parameters())
        opt = tr.make_optimizer("adamw8bit", params, 2e-3, BETAS, 0.0)
        losses = []
        for _ in range(60):
            loss = tr.ttt_loss(target, fusion, draft, batch, n)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 0.5)
            opt.step()
            losses.append(loss.item())
        print(f"\n   8-bit run: loss {losses[0]:.4f} -> {losses[-1]:.4f}, entropy floor {floor:.4f}")
        self.assertGreater(min(losses), floor - 1e-3)
        self.assertLess(losses[-1] - floor, 0.5 * (losses[0] - floor))


if __name__ == "__main__":
    unittest.main()
