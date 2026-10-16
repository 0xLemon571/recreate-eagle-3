import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
from transformers import AutoTokenizer, DynamicCache, LlamaConfig, LlamaForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.models.draft_model import DraftModel  # noqa: E402
from src.models.target_model import TargetLLM, compact_cache  # noqa: E402

H, V, B, T = 32, 100, 2, 6


def make_target(dtype: str) -> TargetLLM:
    torch.manual_seed(0)
    path = tempfile.mkdtemp()
    LlamaForCausalLM(LlamaConfig(hidden_size=H, intermediate_size=64, num_hidden_layers=6,
                                 num_attention_heads=4, vocab_size=V)).save_pretrained(path)
    cfg = dict(name=path, dtype=dtype, device="cpu", cache_dir=None, feature_layer_ids=[0, 2, 5])
    with mock.patch.object(AutoTokenizer, "from_pretrained", return_value=None):
        return TargetLLM(cfg)


def tree_mask(past: int) -> torch.Tensor:
    """Prefix of `past` tokens + two sibling chains of 2 nodes: [A0, A1, B0, B1]."""
    m = torch.zeros(4, 4, dtype=torch.bool)
    m[0, 0] = m[1, 0] = m[1, 1] = m[2, 2] = m[3, 2] = m[3, 3] = True
    return torch.cat([torch.ones(4, past, dtype=torch.bool), m], 1)[None, None]


class TestDraftModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.target = make_target("float32")
        cls.draft = DraftModel(cls.target)

    def setUp(self):
        torch.manual_seed(1)
        self.g = torch.randn(B, T, H)
        self.tok = torch.randint(0, V, (B, T))

    # structure
    def test_output_shapes_and_dtypes(self):
        a, logits = self.draft(self.g, self.tok)
        self.assertEqual((a.shape, a.dtype), ((B, T, H), torch.float32))
        self.assertEqual((logits.shape, logits.dtype), ((B, T, V), torch.float32))

    def test_fc_is_bias_free_2h_to_h_and_all_float32(self):
        self.assertEqual(tuple(self.draft.fc.weight.shape), (H, 2 * H))
        self.assertIsNone(self.draft.fc.bias)
        self.assertTrue(all(p.dtype == torch.float32 for p in self.draft.parameters()))

    def test_only_fc_and_decoder_are_draft_parameters(self):
        self.assertEqual({n.split(".")[0] for n, _ in self.draft.named_parameters()}, {"fc", "decoder"})
        keys = list(self.draft.state_dict())
        self.assertFalse(any(k.startswith(("embed", "lm_head", "norm", "_shared")) for k in keys))

    def test_shares_target_embedding_norm_and_lm_head(self):
        embed, norm, head = self.draft._shared
        self.assertIs(embed, self.target.embed_tokens)
        self.assertIs(norm, self.target.model.model.norm)
        self.assertIs(head, self.target.lm_head)

    def test_logits_are_lm_head_of_normed_a(self):
        a, logits = self.draft(self.g, self.tok)
        _, norm, head = self.draft._shared
        torch.testing.assert_close(logits, head(norm(a)).float())

    # inputs actually used
    def test_feature_and_shifted_token_both_change_the_output(self):
        a, _ = self.draft(self.g, self.tok)
        a_tok, _ = self.draft(self.g, (self.tok + 1) % V)
        a_feat, _ = self.draft(self.g + 1.0, self.tok)
        self.assertFalse(torch.allclose(a, a_tok))
        self.assertFalse(torch.allclose(a, a_feat))

    def test_causal_attention(self):
        a, _ = self.draft(self.g, self.tok)
        tok2, g2 = self.tok.clone(), self.g.clone()
        tok2[:, -1] = (tok2[:, -1] + 1) % V
        g2[:, -1] += 1.0
        a2, _ = self.draft(g2, tok2)
        torch.testing.assert_close(a[:, :-1], a2[:, :-1], atol=1e-6, rtol=0)
        self.assertFalse(torch.allclose(a[:, -1], a2[:, -1]))

    def test_explicit_default_position_ids_match(self):
        pos = torch.arange(T)[None]
        a, _ = self.draft(self.g, self.tok)
        a2, _ = self.draft(self.g, self.tok, position_ids=pos)
        torch.testing.assert_close(a, a2)

    # gradients
    def test_gradients_reach_draft_and_feature_but_not_target(self):
        self.draft.zero_grad()
        g = self.g.clone().requires_grad_()
        _, logits = self.draft(g, self.tok)
        logits.sum().backward()
        self.assertGreater(g.grad.abs().sum().item(), 0)
        self.assertGreater(self.draft.fc.weight.grad.abs().sum().item(), 0)
        self.assertTrue(all(p.grad is None for p in self.target.parameters()))
        self.assertFalse(any(p.requires_grad for p in self.target.parameters()))

    # KV cache and tree mask
    def test_incremental_decoding_with_cache_matches_full_sequence(self):
        g, tok = self.g[:1], self.tok[:1]
        full, _ = self.draft(g, tok)
        cache = DynamicCache()
        a1, _ = self.draft(g[:, :4], tok[:, :4], past_key_values=cache)
        a2, _ = self.draft(g[:, 4:], tok[:, 4:], past_key_values=cache)
        torch.testing.assert_close(torch.cat([a1, a2], 1), full, atol=1e-5, rtol=0)
        self.assertEqual(cache.get_seq_length(), T)

    def _tree_run(self):
        g, tok = self.g[:1, :4], self.tok[:1, :4]
        gt, tt = torch.randn(1, 4, H), torch.randint(0, V, (1, 4))
        cache = DynamicCache()
        self.draft(g, tok, past_key_values=cache)
        a, _ = self.draft(gt, tt, position_ids=torch.tensor([[4, 5, 4, 5]]),
                          attention_mask=tree_mask(4), past_key_values=cache)
        return g, tok, gt, tt, a, cache

    def test_tree_mask_branches_match_their_linear_sequences(self):
        g, tok, gt, tt, a, cache = self._tree_run()
        self.assertEqual(cache.get_seq_length(), 8)
        for sl in (slice(0, 2), slice(2, 4)):
            ref, _ = self.draft(torch.cat([g, gt[:, sl]], 1), torch.cat([tok, tt[:, sl]], 1))
            torch.testing.assert_close(a[:, sl], ref[:, 4:], atol=1e-5, rtol=0)

    def test_compact_cache_keeps_only_the_accepted_path(self):
        g, tok, gt, tt, _, cache = self._tree_run()
        accepted = [2, 3]                                   # chain B
        compact_cache(cache, 4, torch.tensor(accepted))
        self.assertEqual(cache.get_seq_length(), 6)
        gn, tn = torch.randn(1, 1, H), torch.randint(0, V, (1, 1))
        a, _ = self.draft(gn, tn, past_key_values=cache)
        ref, _ = self.draft(torch.cat([g, gt[:, accepted], gn], 1), torch.cat([tok, tt[:, accepted], tn], 1))
        torch.testing.assert_close(a[:, -1], ref[:, -1], atol=1e-5, rtol=0)


class TestDraftModelWithBfloat16Target(unittest.TestCase):
    def test_float32_draft_runs_on_bfloat16_target(self):
        target = make_target("bfloat16")
        draft = DraftModel(target)
        a, logits = draft(torch.randn(B, T, H), torch.randint(0, V, (B, T)))
        self.assertEqual((a.dtype, logits.dtype), (torch.float32, torch.float32))
        self.assertTrue(torch.isfinite(a).all() and torch.isfinite(logits).all())


if __name__ == "__main__":
    unittest.main()
