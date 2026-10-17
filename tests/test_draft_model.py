import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.models.draft_model import DraftModel  # noqa: E402
from src.models.target_model import TargetLLM  # noqa: E402
from src.training.train import causal_mask, shift  # noqa: E402

H, V, T = 32, 100, 7


def make_target() -> TargetLLM:
    torch.manual_seed(0)
    path = tempfile.mkdtemp()
    LlamaForCausalLM(LlamaConfig(hidden_size=H, intermediate_size=64, num_hidden_layers=6, num_attention_heads=4,
                                 num_key_value_heads=2, vocab_size=V)).save_pretrained(path)
    cfg = dict(name=path, dtype="float32", device="cpu", cache_dir=None, feature_layer_ids=[0, 2, 5])
    with mock.patch.object(AutoTokenizer, "from_pretrained", return_value=None):
        return TargetLLM(cfg)


def bool_mask(q_len: int, allowed_cols: list[list[int]], kv_len: int) -> torch.Tensor:
    m = torch.zeros(q_len, kv_len, dtype=torch.bool)
    for r, cols in enumerate(allowed_cols):
        m[r, cols] = True
    return m[None, None]


class TestDraftModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.target = make_target()
        torch.manual_seed(1)
        cls.draft = DraftModel(cls.target, draft_vocab_size=40)
        cls.draft.set_vocab(torch.arange(3, 83, 2))

    def setUp(self):
        torch.manual_seed(2)
        self.g = torch.randn(1, T, H)
        self.tok = torch.randint(0, V, (1, T))
        self.pos = torch.arange(T)[None]

    def test_reference_module_names_and_shapes(self):
        sd = self.draft.state_dict()
        self.assertEqual(tuple(sd["midlayer.self_attn.q_proj.weight"].shape), (H, 2 * H))
        self.assertEqual(tuple(sd["midlayer.self_attn.k_proj.weight"].shape), (H // 2, 2 * H))
        self.assertEqual(tuple(sd["lm_head.weight"].shape), (40, H))
        for k in ("midlayer.hidden_norm.weight", "midlayer.input_layernorm.weight",
                  "midlayer.post_attention_layernorm.weight", "norm.weight", "d2t", "t2d"):
            self.assertIn(k, sd)
        self.assertFalse(any(k.startswith("embed") for k in sd))

    def test_embedding_is_the_frozen_target_embedding(self):
        self.assertIs(self.draft._shared[0], self.target.embed_tokens)
        self.assertFalse(any(p is self.target.embed_tokens.weight for p in self.draft.parameters()))

    def test_vocab_maps_draft_index_to_target_token(self):
        used = torch.arange(3, 83, 2)
        idx = torch.arange(40)
        self.assertTrue(torch.equal(idx + self.draft.d2t[idx], used))
        self.assertEqual(int(self.draft.t2d.sum()), 40)
        self.assertTrue(self.draft.t2d[used].all())

    def test_ttt_step_0_equals_cached_inference_forward(self):
        mask = causal_mask(torch.ones(1, T, dtype=torch.long))
        h0, _ = self.draft.midlayer(self.draft.embed(self.tok), self.g, self.pos, mask, cache=[[], []], ttt=True)
        a, _ = self.draft(self.g, self.tok, self.pos, torch.ones(T, T, dtype=torch.bool).tril()[None, None])
        torch.testing.assert_close(h0, a)

    def test_ttt_steps_1_and_2_equal_a_tree_chain_at_inference(self):
        """Step k at position t = depth-k tree node at position t+k that sees the true-feature prefix 0..t and its
        own ancestors only."""
        d = self.draft
        mask = causal_mask(torch.ones(1, T, dtype=torch.long))
        tok1, tok2 = shift(self.tok), shift(shift(self.tok))
        h0, cache = d.midlayer(d.embed(self.tok), self.g, self.pos, mask, cache=[[], []], ttt=True)
        h1, cache = d.midlayer(d.embed(tok1), h0, self.pos, mask, cache=cache, ttt=True)
        h2, _ = d.midlayer(d.embed(tok2), h1, self.pos, mask, cache=cache, ttt=True)
        _, kv = d(self.g, self.tok, self.pos, torch.ones(T, T, dtype=torch.bool).tril()[None, None])
        for t in range(T - 2):
            prefix = list(range(t + 1))
            a1, kv1 = d(h0[:, t:t + 1], tok1[:, t:t + 1], torch.tensor([[t + 1]]),
                        bool_mask(1, [prefix + [T]], T + 1), past=kv)
            a2, _ = d(a1, tok2[:, t:t + 1], torch.tensor([[t + 2]]), bool_mask(1, [prefix + [T, T + 1]], T + 2), past=kv1)
            torch.testing.assert_close(a1[:, 0], h1[:, t])
            torch.testing.assert_close(a2[:, 0], h2[:, t])

    def test_ttt_padding_keys_are_ignored(self):
        attn = torch.ones(1, T + 2, dtype=torch.long)
        attn[:, T:] = 0
        g = torch.cat([self.g, 100 * torch.randn(1, 2, H)], 1)
        tok = torch.cat([self.tok, torch.randint(0, V, (1, 2))], 1)
        h, _ = self.draft.midlayer(self.draft.embed(tok), g, torch.arange(T + 2)[None], causal_mask(attn),
                                   cache=[[], []], ttt=True)
        ref, _ = self.draft.midlayer(self.draft.embed(self.tok), self.g, self.pos,
                                     causal_mask(torch.ones(1, T, dtype=torch.long)), cache=[[], []], ttt=True)
        torch.testing.assert_close(h[:, :T], ref)

    def test_past_cache_is_not_modified(self):
        _, kv = self.draft(self.g, self.tok, self.pos, torch.ones(T, T, dtype=torch.bool).tril()[None, None])
        k0 = kv[0].clone()
        self.draft(self.g[:, :1], self.tok[:, :1], torch.tensor([[T]]), torch.ones(1, 1, 1, T + 1, dtype=torch.bool), past=kv)
        self.assertTrue(torch.equal(kv[0], k0))


if __name__ == "__main__":
    unittest.main()
