import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.run_generation import DraftState, draft_tree, evaluate_posterior, generate  # noqa: E402
from src.evaluation.evaluate_benchmark import vanilla_generate  # noqa: E402
from src.models.draft_model import DraftModel  # noqa: E402
from src.models.feature_fusion import FeatureFusion  # noqa: E402
from tests.test_draft_model import H, V, make_target  # noqa: E402

CFG = dict(total_token=12, depth=4, top_k=3, temperature=0, max_new_tokens=40)


class TestDraftTree(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.target = make_target()
        torch.manual_seed(4)
        cls.fusion, cls.draft = FeatureFusion(H), DraftModel(cls.target, draft_vocab_size=50)
        cls.draft.set_vocab(torch.arange(0, V, 2))

    def build(self):
        torch.manual_seed(5)
        ids = torch.randint(0, V, (1, 9))
        out = self.target(ids)
        tokens = torch.cat([ids[:, 1:], torch.tensor([[7]])], 1)
        return draft_tree(self.draft, DraftState(), self.fusion(out.hidden_states), tokens,
                          CFG["total_token"] - 1, CFG["depth"], CFG["top_k"])

    def test_shapes_root_and_draft_vocab_tokens(self):
        tokens, retrieve, mask, pos = self.build()
        n = CFG["total_token"]
        self.assertEqual((tokens.shape, mask.shape, pos.shape), ((1, n), (n, n), (n,)))
        self.assertEqual(tokens[0, 0].item(), 7)
        self.assertTrue(all(t % 2 == 0 for t in tokens[0, 1:].tolist()))      # only draft-vocab target ids

    def test_mask_is_ancestors_and_positions_are_depths(self):
        tokens, retrieve, mask, pos = self.build()
        self.assertTrue(mask[:, 0].all() and mask.diagonal().all())
        torch.testing.assert_close(pos, mask.sum(1) - 1)
        for row in retrieve.tolist():
            path = [i for i in row if i >= 0]
            self.assertEqual(path[0], 0)
            for d, node in enumerate(path):
                self.assertEqual(pos[node].item(), d)
                self.assertEqual(set(torch.nonzero(mask[node]).view(-1).tolist()), set(path[: d + 1]))

    def test_every_node_is_on_some_retrieve_path(self):
        _, retrieve, _, _ = self.build()
        self.assertEqual(set(retrieve.view(-1).tolist()) - {-1}, set(range(CFG["total_token"])))


class TestEvaluatePosterior(unittest.TestCase):
    def test_picks_longest_matching_prefix(self):
        cands = torch.tensor([[5, 1, 2, -1], [5, 1, 3, 4], [5, 2, 3, 4]])
        logits = torch.full((3, 4, 6), -9.0)
        argmax = torch.tensor([[1, 3, 4, 0], [1, 3, 4, 0], [1, 3, 4, 0]])  # target continues 1, 3, 4
        logits.scatter_(2, argmax[..., None], 9.0)
        best, acc, nxt = evaluate_posterior(logits, cands)
        self.assertEqual((best, acc), (1, 3))
        self.assertEqual(nxt.argmax().item(), 0)

    def test_nothing_accepted(self):
        cands = torch.tensor([[5, 1], [5, 2]])
        logits = torch.zeros(2, 2, 4)
        logits[:, 0, 3] = 1
        best, acc, _ = evaluate_posterior(logits, cands)
        self.assertEqual((best, acc), (0, 0))


class TestLossless(unittest.TestCase):
    """Greedy speculative decoding returns exactly the vanilla greedy sequence (float32, no ties)."""

    @classmethod
    def setUpClass(cls):
        cls.target = make_target()

    def check(self, seed):
        torch.manual_seed(seed)
        fusion, draft = FeatureFusion(H), DraftModel(self.target, draft_vocab_size=60)
        draft.set_vocab(torch.randperm(V)[:60])
        ids = torch.randint(0, V, (1, 10))
        new, lengths = generate(self.target, fusion, draft, ids, CFG, stop_ids=[-1])
        ref = vanilla_generate(self.target, ids, CFG, {-1})
        self.assertTrue(torch.equal(new, ref))
        self.assertGreaterEqual(sum(lengths), len(new))

    def test_random_draft(self):
        for seed in range(3):
            self.check(seed)

    def test_perfect_draft_accepts_full_depth(self):
        """With the draft replaced by the target's own greedy continuation, every round accepts depth + 1 tokens."""
        torch.manual_seed(0)
        fusion, draft = FeatureFusion(H), DraftModel(self.target, draft_vocab_size=V)
        draft.set_vocab(torch.arange(V))
        ids = torch.randint(0, V, (1, 10))
        ref = vanilla_generate(self.target, ids, CFG, {-1})
        long_ref = vanilla_generate(self.target, ids, {**CFG, "max_new_tokens": 80}, {-1})   # oracle runs past the end
        import scripts.run_generation as rg
        orig = rg.draft_tree

        def oracle(d, state, hidden, tokens, total, depth, top_k):
            out = orig(d, state, hidden, tokens, total, depth, top_k)
            seq = torch.cat([ids, long_ref[None]], 1)[0].tolist()
            n = len(state)                      # draft entry j pairs g_j with x_{j+1}: the pending token is x_n
            chain = seq[n: n + depth + 1]
            k = len(chain) - 1
            tokens_ = torch.tensor([chain])
            mask = torch.ones(k + 1, k + 1, dtype=torch.bool).tril()
            return tokens_, torch.arange(k + 1)[None], mask, torch.arange(k + 1)

        with unittest.mock.patch.object(rg, "draft_tree", oracle):
            new, lengths = generate(self.target, fusion, draft, ids, CFG, stop_ids=[-1])
        self.assertTrue(torch.equal(new, ref))
        self.assertTrue(all(l == CFG["depth"] + 1 for l in lengths[:-1]))


if __name__ == "__main__":
    unittest.main()
