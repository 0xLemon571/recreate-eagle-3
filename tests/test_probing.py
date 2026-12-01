import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from transformers import LlamaConfig, LlamaForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.probing.probes import (NORMED, LinearProbe, capture, gather, next_token_targets, probe_splits,  # noqa: E402
                                root_id)
from src.training.train import split_ids  # noqa: E402

H, V, L = 32, 100, 28


class TestProbing(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cls.model = LlamaForCausalLM(LlamaConfig(hidden_size=H, intermediate_size=64, num_hidden_layers=L,
                                                 num_attention_heads=4, num_key_value_heads=2,
                                                 vocab_size=V)).eval()

    def test_capture_matches_output_hidden_states(self):
        ids = torch.randint(0, V, (2, 9))
        attn = torch.ones_like(ids)
        attn[1, 6:] = 0
        with torch.no_grad():
            hs = self.model.model(input_ids=ids, attention_mask=attn, output_hidden_states=True).hidden_states
        keys = [str(i) for i in range(L + 1)] + [NORMED]
        out = capture(self.model, ids, attn, keys)
        for i in range(L):
            torch.testing.assert_close(out[str(i)], hs[i])
        torch.testing.assert_close(out[NORMED], hs[L])
        torch.testing.assert_close(self.model.model.norm(out[str(L)]), hs[L])   # raw last layer, before the norm

    def test_early_exit_and_hooks_removed(self):
        mods = [self.model.model.embed_tokens, self.model.model.norm, *self.model.model.layers]
        before = [len(m._forward_hooks) for m in mods]          # transformers keeps hooks of its own
        calls = []
        h = self.model.model.layers[3].register_forward_hook(lambda *a: calls.append(1))
        ids = torch.randint(0, V, (1, 5))
        out = capture(self.model, ids, torch.ones_like(ids), ["0", "2"])
        h.remove()
        self.assertEqual(calls, [])                              # layer 3 (key 4) never ran
        self.assertEqual(set(out), {"0", "2"})
        self.assertEqual([len(m._forward_hooks) for m in mods], before)

    def test_next_token_alignment(self):
        ids = torch.tensor([[10, 11, 12, 13, 14, 0], [20, 21, 22, 0, 0, 0]])
        attn = torch.tensor([[1, 1, 1, 1, 1, 0], [1, 1, 1, 0, 0, 0]])
        assistant = torch.tensor([[0, 0, 1, 1, 1, 0], [0, 1, 1, 0, 0, 0]]).bool()
        valid, y = next_token_targets(ids, attn, assistant)
        self.assertEqual(y.tolist(), [12, 13, 14, 21, 22])
        h = torch.arange(12).view(2, 6, 1).float()               # h value = flat position index
        self.assertEqual(gather(h, valid).flatten().tolist(), [1, 2, 3, 6, 7])   # predictors sit one step earlier

    def test_folded_probe_is_affine_equivalent(self):
        torch.manual_seed(1)
        p = LinearProbe(H, V)
        torch.nn.init.normal_(p.linear.weight), torch.nn.init.normal_(p.linear.bias)
        p.mu.normal_(), p.sigma.uniform_(0.5, 3)
        h = torch.randn(7, H) * 50
        W, b = p.folded()
        torch.testing.assert_close(p(h), h @ W.T + b, rtol=1e-4, atol=1e-3)

    def test_splits_have_no_shared_roots(self):
        path = Path(tempfile.mkdtemp()) / "d.jsonl"
        with open(path, "w") as f:
            for r in range(300):
                for c in range(r % 3 + 1):
                    f.write(json.dumps({"id": f"r{r}_{c}", "conversations": []}) + "\n")
        s = probe_splits(str(path), 0.1, 0, 0.1, 0)
        self.assertEqual(s["test"], split_ids(str(path), 0.1, 0)[1])
        roots = {k: {root_id(i) for i in s[k]} for k in ("train", "val", "test")}
        self.assertFalse(roots["train"] & roots["val"] or roots["train"] & roots["test"] or roots["val"] & roots["test"])
        self.assertTrue(s["dropped_siblings"])
        self.assertTrue(s["test_no_sibling"] <= s["test"])


if __name__ == "__main__":
    unittest.main()
