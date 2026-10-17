import math
import sys
import unittest
from pathlib import Path
from unittest import mock

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import src.training.train as tr  # noqa: E402
from src.models.draft_model import DraftModel  # noqa: E402
from src.models.feature_fusion import FeatureFusion  # noqa: E402
from tests.test_draft_model import H, V, make_target  # noqa: E402


class TestHelpers(unittest.TestCase):
    def test_shift_moves_left_and_zero_fills(self):
        x = torch.tensor([[1, 2, 3, 4]])
        self.assertTrue(torch.equal(tr.shift(x), torch.tensor([[2, 3, 4, 0]])))

    def test_causal_mask_blocks_future_and_padding(self):
        m = tr.causal_mask(torch.tensor([[1, 1, 0]]))
        allowed = m[0, 0] == 0
        self.assertTrue(torch.equal(allowed, torch.tensor([[1, 0, 0], [1, 1, 0], [1, 1, 0]], dtype=torch.bool)))

    def test_lr_log_warmup_then_linear_decay(self):
        lr = lambda s: tr.lr_at(s, 1.0, 10, 110)
        self.assertEqual(lr(0), 0.0)
        self.assertAlmostEqual(lr(4), math.log(5) / math.log(10))
        self.assertAlmostEqual(lr(10), 1.0)
        self.assertAlmostEqual(lr(60), 0.5)
        self.assertEqual(lr(110), 0.0)

    def test_draft_vocab_is_most_frequent_assistant_tokens_padded_with_lowest_unused_ids(self):
        data = mock.Mock(items=[{"input_ids": torch.tensor([5, 7, 7, 9, 9, 9]),
                                 "assistant_mask": torch.tensor([0, 1, 1, 1, 1, 1], dtype=torch.bool)}])
        self.assertEqual(tr.build_draft_vocab(data, 2).tolist(), [7, 9])
        self.assertEqual(tr.build_draft_vocab(data, 4).tolist(), [0, 1, 7, 9])


class TestTTTLoss(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.target = make_target()

    def setUp(self):
        torch.manual_seed(3)
        self.fusion, self.draft = FeatureFusion(H), DraftModel(self.target, draft_vocab_size=V)
        self.draft.set_vocab(torch.arange(V))
        ids = torch.randint(0, V, (2, 12))
        assistant = torch.zeros(2, 12, dtype=torch.bool)
        assistant[:, 4:] = True
        self.batch = dict(input_ids=ids, attention_mask=torch.ones(2, 12, dtype=torch.long), assistant_mask=assistant)

    def test_total_is_decay_weighted_sum_and_only_draft_side_gets_gradients(self):
        loss, ls, accs = tr.ttt_loss(self.target, self.fusion, self.draft, self.batch, 4, 0.8)
        self.assertAlmostEqual(loss.item(), sum(0.8 ** i * l for i, l in enumerate(ls)), places=4)
        self.assertEqual((len(ls), len(accs)), (4, 4))
        loss.backward()
        self.assertGreater(self.fusion.fc.weight.grad.abs().sum().item(), 0)
        self.assertGreater(self.draft.lm_head.weight.grad.abs().sum().item(), 0)
        self.assertTrue(all(p.grad is None for p in self.target.parameters()))

    def test_no_assistant_tokens_gives_zero_loss(self):
        self.batch["assistant_mask"][:] = False
        loss, _, _ = tr.ttt_loss(self.target, self.fusion, self.draft, self.batch, 3, 0.8)
        self.assertEqual(loss.item(), 0.0)

    def test_training_a_fixed_batch_raises_step_0_accuracy(self):
        params = list(self.fusion.parameters()) + list(self.draft.parameters())
        opt = torch.optim.AdamW(params, lr=3e-3)
        _, _, acc0 = tr.ttt_loss(self.target, self.fusion, self.draft, self.batch, 2, 0.8)
        for _ in range(60):
            loss, _, _ = tr.ttt_loss(self.target, self.fusion, self.draft, self.batch, 2, 0.8)
            opt.zero_grad()
            loss.backward()
            opt.step()
        _, _, acc1 = tr.ttt_loss(self.target, self.fusion, self.draft, self.batch, 2, 0.8)
        self.assertGreater(acc1[0], acc0[0] + 0.3)


if __name__ == "__main__":
    unittest.main()
