import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import src.training.train as tr  # noqa: E402
from src.models.draft_model import DraftModel  # noqa: E402
from src.models.feature_fusion import FeatureFusion  # noqa: E402
from src.models.target_model import TargetLLM  # noqa: E402
from src.training.loss import token_loss  # noqa: E402

H, V, B, T = 32, 100, 2, 9


class Spy:
    """Wraps the draft model and records (feature, tokens, a, logits) of every call."""

    def __init__(self, draft):
        self.draft, self.calls = draft, []

    def __call__(self, feature, tokens):
        a, logits = self.draft(feature, tokens)
        self.calls.append((feature, tokens, a, logits))
        return a, logits


class TestTrainTimeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        path = tempfile.mkdtemp()
        model = LlamaForCausalLM(LlamaConfig(hidden_size=H, intermediate_size=64, num_hidden_layers=6,
                                             num_attention_heads=4, vocab_size=V))
        model.lm_head.weight.data *= 5                      # non-uniform target distributions
        model.save_pretrained(path)
        cfg = dict(name=path, dtype="float32", device="cpu", cache_dir=None, feature_layer_ids=[0, 2, 5])
        with mock.patch.object(AutoTokenizer, "from_pretrained", return_value=None):
            cls.target = TargetLLM(cfg)

    def setUp(self):
        torch.manual_seed(1)
        self.fusion = FeatureFusion(H)
        self.draft = DraftModel(self.target)
        ids = torch.randint(0, V, (B, T))
        attn = torch.ones(B, T, dtype=torch.long)
        attn[1, 7:] = 0                                      # sequence 1 is right-padded
        assistant = torch.zeros(B, T, dtype=torch.bool)
        assistant[0, 3:] = True
        assistant[1, 3:7] = True
        self.batch = dict(input_ids=ids, attention_mask=attn, assistant_mask=assistant)

    def loss(self, n, draft=None, batch=None):
        return tr.ttt_loss(self.target, self.fusion, draft or self.draft, batch or self.batch, n)

    def reference(self, n):
        """Independent per-position implementation of the approved procedure."""
        ids, attn, asst = (self.batch[k] for k in ("input_ids", "attention_mask", "assistant_mask"))
        out = self.target(ids, attention_mask=attn)
        feat, tok = self.fusion(out.hidden_states)[:, :-1], ids[:, 1:]
        step_losses = []
        for k in range(1, n + 1):
            a, lg = self.draft(feat, tok)
            vals = [F.cross_entropy(lg[b, t][None], F.softmax(out.logits[b, t + k], -1)[None])
                    for b in range(B) for t in range(T - 1 - k) if asst[b, t + k + 1]]
            step_losses.append(torch.stack(vals).mean())
            feat, tok = a, lg.argmax(-1)
        return torch.stack(step_losses).mean()

    # procedure
    def test_matches_independent_reference_for_1_to_4_steps(self):
        for n in (1, 2, 3, 4):
            torch.testing.assert_close(self.loss(n), self.reference(n), atol=1e-5, rtol=1e-5)

    def test_one_draft_call_per_step(self):
        for n in (1, 2, 4):
            spy = Spy(self.draft)
            self.loss(n, spy)
            self.assertEqual(len(spy.calls), n)

    def test_step_1_uses_g_and_the_training_data_token(self):
        spy = Spy(self.draft)
        self.loss(3, spy)
        feature, tokens, _, _ = spy.calls[0]
        out = self.target(self.batch["input_ids"], attention_mask=self.batch["attention_mask"])
        torch.testing.assert_close(feature, self.fusion(out.hidden_states)[:, :-1])
        self.assertTrue(torch.equal(tokens, self.batch["input_ids"][:, 1:]))

    def test_later_steps_use_previous_a_and_previous_argmax_token(self):
        spy = Spy(self.draft)
        self.loss(4, spy)
        for prev, cur in zip(spy.calls, spy.calls[1:]):
            self.assertIs(cur[0], prev[2])                              # previous `a` replaces g
            self.assertTrue(torch.equal(cur[1], prev[3].argmax(-1)))     # draft-sampled token, not training data

    def test_loss_is_the_mean_of_per_step_losses_with_shift_k(self):
        spy = Spy(self.draft)
        total = self.loss(3, spy)
        out = self.target(self.batch["input_ids"], attention_mask=self.batch["attention_mask"])
        pred_mask = self.batch["assistant_mask"][:, 1:]
        steps = [token_loss(lg, out.logits[:, :-1], pred_mask, shift=k)
                 for k, (_, _, _, lg) in enumerate(spy.calls, start=1)]
        torch.testing.assert_close(total, torch.stack(steps).mean(), atol=1e-5, rtol=1e-5)

    # gradients
    def test_a_is_not_detached_between_steps(self):
        spy = Spy(self.draft)
        self.loss(2, spy)
        out = self.target(self.batch["input_ids"], attention_mask=self.batch["attention_mask"])
        step2 = token_loss(spy.calls[1][3], out.logits[:, :-1], self.batch["assistant_mask"][:, 1:], shift=2)
        (grad,) = torch.autograd.grad(step2, spy.calls[0][2], retain_graph=True)   # d(step-2 loss)/d(step-1 a)
        self.assertGreater(grad.abs().sum().item(), 0)

    def test_only_fusion_and_draft_receive_gradients(self):
        self.loss(2).backward()
        for module in (self.fusion, self.draft):
            self.assertTrue(all(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters()))
        self.assertTrue(all(p.grad is None for p in self.target.parameters()))

    # masking
    def test_no_assistant_tokens_gives_zero_loss(self):
        batch = {**self.batch, "assistant_mask": torch.zeros(B, T, dtype=torch.bool)}
        self.assertEqual(self.loss(2, batch=batch).item(), 0.0)

    def test_padding_content_does_not_change_the_loss(self):
        batch = {k: v.clone() for k, v in self.batch.items()}
        batch["input_ids"][1, 7:] = (batch["input_ids"][1, 7:] + 5) % V
        torch.testing.assert_close(self.loss(3, batch=batch), self.loss(3), atol=1e-5, rtol=1e-5)

    # config handling
    def test_null_config_entries_stop_training_before_anything_is_loaded(self):
        cfg = {"data": {"path": None, "max_length": None}, "train": {}}
        with self.assertRaisesRegex(ValueError, "path"):
            tr.train(cfg)

    # learning signal
    def entropy_floor(self, n):
        """The loss cannot go below the target's own entropy at the scored positions (Gibbs' inequality)."""
        ids, attn, asst = (self.batch[k] for k in ("input_ids", "attention_mask", "assistant_mask"))
        pr = F.softmax(self.target(ids, attention_mask=attn).logits, -1)
        ent = -(pr * pr.clamp_min(1e-30).log()).sum(-1)
        per_step = [torch.stack([ent[b, t + k] for b in range(B) for t in range(T - 1 - k) if asst[b, t + k + 1]]).mean()
                    for k in range(1, n + 1)]
        return torch.stack(per_step).mean().item()

    def test_training_on_a_fixed_batch_approaches_the_entropy_floor_and_never_goes_below_it(self):
        n, floor = 2, self.entropy_floor(2)
        torch.manual_seed(2)
        fusion, draft = FeatureFusion(H), DraftModel(self.target)
        params = list(fusion.parameters()) + list(draft.parameters())
        opt = torch.optim.AdamW(params, lr=2e-3, betas=(0.9, 0.95), weight_decay=0.0)
        losses = []
        for _ in range(40):
            loss = tr.ttt_loss(self.target, fusion, draft, self.batch, n)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 0.5)
            opt.step()
            losses.append(loss.item())
        self.assertGreater(min(losses), floor - 1e-3)                        # below the floor would mean a bug
        self.assertLess(losses[-1] - floor, 0.5 * (losses[0] - floor))       # the gap to the floor at least halves


if __name__ == "__main__":
    unittest.main()
