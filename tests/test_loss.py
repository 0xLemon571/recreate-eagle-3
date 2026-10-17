import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.training.loss import accuracy, target_distribution, token_loss  # noqa: E402


class TestTargetDistribution(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.logits = torch.randn(2, 5, 10)
        self.t2d = torch.zeros(10, dtype=torch.bool)
        self.t2d[[1, 4, 6, 9]] = True

    def test_softmax_over_draft_vocab_columns_only(self):
        p, _ = target_distribution(self.logits, self.t2d)
        torch.testing.assert_close(p, torch.softmax(self.logits[..., [1, 4, 6, 9]], -1))
        torch.testing.assert_close(p.sum(-1), torch.ones(2, 5))

    def test_in_vocab_flags_target_argmax_in_draft_vocab(self):
        _, in_vocab = target_distribution(self.logits, self.t2d)
        self.assertTrue(torch.equal(in_vocab, self.t2d[self.logits.argmax(-1)]))

    def test_no_gradient_to_target(self):
        logits = self.logits.clone().requires_grad_()
        p, _ = target_distribution(logits, self.t2d)
        self.assertFalse(p.requires_grad)


class TestTokenLoss(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.q = torch.randn(2, 5, 4, requires_grad=True)
        self.p = torch.softmax(torch.randn(2, 5, 4), -1)
        self.mask = torch.tensor([[1, 1, 0, 1, 0], [0, 1, 1, 1, 1]], dtype=torch.bool)

    def test_matches_manual_soft_cross_entropy_mean_over_all_positions(self):
        ce = -(self.p * torch.log_softmax(self.q, -1)).sum(-1)
        ref = (ce * self.mask).sum() / self.mask.numel()          # reference: .mean() over B*T, masked count as 0
        torch.testing.assert_close(token_loss(self.q, self.p, self.mask), ref)

    def test_masked_positions_get_no_gradient(self):
        token_loss(self.q, self.p, self.mask).backward()
        self.assertTrue((self.q.grad[~self.mask] == 0).all())
        self.assertTrue((self.q.grad[self.mask].abs().sum(-1) > 0).all())

    def test_minimum_is_target_entropy(self):
        logq = torch.log(self.p).requires_grad_()
        ent = -(self.p * torch.log(self.p)).sum(-1)
        torch.testing.assert_close(token_loss(logq, self.p, self.mask), (ent * self.mask).sum() / self.mask.numel())


class TestAccuracy(unittest.TestCase):
    def test_hits_on_mask_over_loss_mask_count(self):
        p = torch.zeros(1, 4, 3)
        p[0, torch.arange(4), torch.tensor([0, 1, 2, 0])] = 1
        q = torch.zeros(1, 4, 3)
        q[0, torch.arange(4), torch.tensor([0, 1, 0, 0])] = 1
        mask = torch.tensor([[True, True, True, False]])           # last position: target token not in draft vocab
        loss_mask = torch.ones(1, 4, dtype=torch.bool)
        self.assertAlmostEqual(accuracy(q, p, mask, loss_mask), 2 / 4, places=5)


if __name__ == "__main__":
    unittest.main()
