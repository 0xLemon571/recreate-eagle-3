import sys
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.training.loss import token_loss  # noqa: E402

B, T, V = 2, 7, 11


def reference(q, p, mask, shift):
    """Explicit per-position loop: draft position t is scored against target position t + shift."""
    vals = []
    for b in range(q.shape[0]):
        for t in range(q.shape[1] - shift):
            if mask is None or mask[b, t + shift]:
                vals.append(F.cross_entropy(q[b, t][None], F.softmax(p[b, t + shift], -1)[None]))
    return torch.stack(vals).mean()


class TestTokenLoss(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.q = torch.randn(B, T, V)                     # draft logits
        self.p = torch.randn(B, T, V)                     # target logits
        self.mask = torch.ones(B, T, dtype=torch.bool)
        self.mask[1, 4:] = False                          # sequence 1 is right-padded after 4 tokens

    # value
    def test_matches_per_position_loop_without_mask(self):
        for shift in (1, 2, 3):
            torch.testing.assert_close(token_loss(self.q, self.p, shift=shift),
                                       reference(self.q, self.p, None, shift))

    def test_matches_per_position_loop_with_mask(self):
        for shift in (1, 2, 3):
            torch.testing.assert_close(token_loss(self.q, self.p, self.mask, shift=shift),
                                       reference(self.q, self.p, self.mask, shift))

    def test_how_can_i_do_alignment(self):
        # tokens: How(0) can(1) I(2) do(3). The draft at "can" predicts "do";
        # the target's distribution for "do" is its output at "I" (position 2).
        v, do = 6, 3
        draft = torch.zeros(1, 4, v)
        draft[0, 1, do] = 50.0                            # draft at "can" -> "do"
        only_i = torch.tensor([[False, False, True, False]])   # score only the target position "I"

        right = torch.zeros(1, 4, v)
        right[0, 2, do] = 50.0                            # target at "I" -> "do"
        self.assertLess(token_loss(draft, right, only_i, shift=1).item(), 1e-6)

        for wrong_pos in (1, 3):                          # target peaked at a neighbouring position
            wrong = torch.zeros(1, 4, v)
            wrong[0, wrong_pos, do] = 50.0
            self.assertGreater(token_loss(draft, wrong, only_i, shift=1).item(), 1.0)

    # masking and reduction
    def test_padding_content_is_ignored(self):
        q2, p2 = self.q.clone(), self.p.clone()
        p2[1, 4:] = 99.0                                  # padded target positions
        q2[1, 3:] = -50.0                                 # draft positions whose target is padded
        torch.testing.assert_close(token_loss(q2, p2, self.mask), token_loss(self.q, self.p, self.mask))

    def test_mean_is_over_valid_positions_not_over_sequences(self):
        m = token_loss(self.q, self.p, self.mask)
        per_seq = [reference(self.q[b:b + 1], self.p[b:b + 1], self.mask[b:b + 1], 1) for b in range(B)]
        self.assertFalse(torch.allclose(m, torch.stack(per_seq).mean()))
        torch.testing.assert_close(m, reference(self.q, self.p, self.mask, 1))

    def test_all_masked_returns_zero_with_finite_gradient(self):
        q = self.q.clone().requires_grad_()
        loss = token_loss(q, self.p, torch.zeros(B, T, dtype=torch.bool))
        loss.backward()
        self.assertEqual(loss.item(), 0.0)
        self.assertTrue(torch.isfinite(q.grad).all())

    # gradients
    def test_gradient_is_softmax_q_minus_p_over_valid_count(self):
        q = self.q.clone().requires_grad_()
        token_loss(q, self.p, self.mask).backward()
        n_valid = self.mask[:, 1:].sum()
        expected = torch.zeros_like(q)
        for b in range(B):
            for t in range(T - 1):
                if self.mask[b, t + 1]:
                    expected[b, t] = (F.softmax(self.q[b, t], -1) - F.softmax(self.p[b, t + 1], -1)) / n_valid
        torch.testing.assert_close(q.grad, expected, atol=1e-6, rtol=1e-5)

    def test_no_gradient_to_target_logits(self):
        p = self.p.clone().requires_grad_()
        token_loss(self.q.clone().requires_grad_(), p).backward()
        self.assertIsNone(p.grad)

    # properties
    def test_minimum_is_the_target_entropy_when_draft_equals_target(self):
        shift = 1
        q = torch.cat([self.p[:, shift:], torch.zeros(B, shift, V)], 1)   # draft at t == target at t + 1
        pr = F.softmax(self.p[:, shift:], -1)
        entropy = -(pr * pr.clamp_min(1e-30).log()).sum(-1).mean()
        torch.testing.assert_close(token_loss(q, self.p), entropy, atol=1e-5, rtol=1e-5)
        self.assertGreater(token_loss(self.q, self.p).item(), entropy.item())   # Gibbs' inequality

    def test_invariant_to_constant_shift_of_draft_logits(self):
        torch.testing.assert_close(token_loss(self.q + 7.0, self.p, self.mask),
                                   token_loss(self.q, self.p, self.mask))

    def test_finite_with_extreme_logits(self):
        loss = token_loss(self.q * 1e4, self.p * 1e4, self.mask)
        self.assertTrue(torch.isfinite(loss))

    def test_bfloat16_inputs_give_float32_loss(self):
        loss = token_loss(self.q.bfloat16(), self.p.bfloat16(), self.mask)
        self.assertEqual((loss.dtype, loss.shape), (torch.float32, ()))


if __name__ == "__main__":
    unittest.main()
