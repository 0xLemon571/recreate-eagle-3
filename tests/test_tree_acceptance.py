import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.run_generation import StaticTree, accept, generate, probs  # noqa: E402
from src.models.draft_model import DraftModel  # noqa: E402
from src.models.feature_fusion import FeatureFusion  # noqa: E402
from src.models.target_model import TargetLLM  # noqa: E402


def logits_from(rows: dict, n_rows: int, v: int) -> torch.Tensor:
    """Target logits (n_rows, v): zeros except one hot argmax per listed row."""
    out = torch.zeros(n_rows, v)
    for r, tok in rows.items():
        out[r, tok] = 10.0
    return out


class TestStaticTree(unittest.TestCase):
    def test_sizes_for_k3_depth4(self):
        t = StaticTree(3, 4)
        self.assertEqual((t.n, t.n_fed), (120, 39))
        self.assertEqual(t.levels, [(0, 3), (3, 12), (12, 39), (39, 120)])

    def test_children_are_contiguous_ranked_slots_of_the_next_level(self):
        t = StaticTree(3, 4)
        self.assertEqual(list(t.children(-1)), [0, 1, 2])
        self.assertEqual(list(t.children(0)), [3, 4, 5])
        self.assertEqual(list(t.children(2)), [9, 10, 11])
        self.assertEqual(list(t.children(3)), [12, 13, 14])
        self.assertEqual(list(t.children(38)), [117, 118, 119])

    def test_every_node_has_exactly_one_parent(self):
        t = StaticTree(3, 4)
        seen = [c for p in [-1] + list(range(t.n_fed)) for c in t.children(p)]
        self.assertEqual(sorted(seen), list(range(t.n)))

    def test_depths(self):
        t = StaticTree(2, 3)
        self.assertEqual(t.depths.tolist(), [1] * 2 + [2] * 4 + [3] * 8)

    def test_verify_mask_lets_each_node_see_prefix_root_ancestors_and_itself_only(self):
        t, past = StaticTree(2, 3), 4
        mask = t.verify_mask(past, "cpu")[0, 0]
        self.assertEqual(mask.shape, (t.n + 1, past + t.n + 1))
        self.assertTrue(mask[:, :past].all())                              # whole prefix
        parent = {c: p for p in [-1] + list(range(t.n_fed)) for c in t.children(p)}
        for i in range(t.n):
            ancestors, node = set(), i
            while node != -1:
                ancestors.add(node)
                node = parent[node]
            expected = {0} | {a + 1 for a in ancestors}                    # root + ancestors + itself (verification index)
            self.assertEqual(set(mask[i + 1, past:].nonzero().flatten().tolist()), expected, f"node {i}")
        self.assertEqual(set(mask[0, past:].nonzero().flatten().tolist()), {0})   # root sees only itself


class TestProbs(unittest.TestCase):
    def test_temperature_zero_is_one_hot_argmax(self):
        p = probs(torch.tensor([0.1, 3.0, -1.0]), 0)
        self.assertEqual(p.tolist(), [0.0, 1.0, 0.0])

    def test_temperature_scales_logits_and_normalises(self):
        logits = torch.randn(5)
        torch.testing.assert_close(probs(logits, 0.7), torch.softmax(logits / 0.7, -1))
        self.assertAlmostEqual(probs(logits, 2.0).sum().item(), 1.0, places=6)

    def test_bfloat16_logits_give_float32_probabilities(self):
        self.assertEqual(probs(torch.randn(5).bfloat16(), 1.0).dtype, torch.float32)


class TestAcceptGreedy(unittest.TestCase):
    """temperature 0: a child is accepted exactly when it is the target's argmax at its parent."""

    def setUp(self):
        self.tree = StaticTree(2, 2)                       # nodes 0,1 | 2,3 (kids of 0) | 4,5 (kids of 1)
        self.tokens = torch.tensor([10, 11, 20, 21, 30, 31])
        self.v = 40
        self.q = torch.full((1 + self.tree.n_fed, self.v), 1 / self.v)     # row 0 root, row j+1 node j

    def run_accept(self, argmax_rows):
        logits = logits_from(argmax_rows, self.tree.n + 1, self.v)         # row 0 root, row j+1 node j
        acc, extra = accept(self.tree, self.tokens, self.q, logits, 0.0)
        return acc, extra.item()

    def test_accepts_the_matching_second_child_then_its_matching_child(self):
        self.assertEqual(self.run_accept({0: 11, 2: 31, 6: 7}), ([1, 5], 7))   # node 5 is a leaf: bonus token 7

    def test_no_child_matches_gives_the_correction_token_only(self):
        self.assertEqual(self.run_accept({0: 5}), ([], 5))

    def test_stops_where_the_target_disagrees(self):
        self.assertEqual(self.run_accept({0: 10, 1: 3}), ([0], 3))

    def test_full_depth_accepted_gives_depth_plus_one_tokens(self):
        acc, extra = self.run_accept({0: 10, 1: 21, 4: 9})
        self.assertEqual((acc, extra), ([0, 3], 9))

    def test_accepted_nodes_form_a_root_to_leaf_chain(self):
        for root_choice in (10, 11):
            acc, _ = self.run_accept({0: root_choice, 1: 20, 2: 31, 3: 30, 4: 21})
            self.assertIn(acc[0], self.tree.children(-1))
            for a, b in zip(acc, acc[1:]):
                self.assertIn(b, self.tree.children(a))


class TestAcceptSampling(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def test_children_are_tried_in_rank_order(self):
        tree, v = StaticTree(2, 1), 4
        tokens = torch.tensor([1, 2])
        q = torch.tensor([[0.1, 0.05, 0.05, 0.8]])                          # q(child 0) = 0.05
        logits = torch.log(torch.tensor([[0.1, 0.4, 0.4, 0.1]] * 3))        # p(child 0) = 0.4 >= q -> always accepted
        for _ in range(50):
            acc, _ = accept(tree, tokens, q, logits, 1.0)
            self.assertEqual(acc, [0])                                      # the second child is never reached

    def test_acceptance_probability_is_min_one_p_over_q(self):
        tree, v, n = StaticTree(1, 1), 3, 4000
        tokens = torch.tensor([0])
        q = torch.tensor([[0.6, 0.2, 0.2]])
        logits = torch.log(torch.tensor([[0.18, 0.41, 0.41]] * 2))          # p/q = 0.3
        hits = sum(len(accept(tree, tokens, q, logits, 1.0)[0]) for _ in range(n))
        self.assertAlmostEqual(hits / n, 0.3, delta=0.03)

    def test_rejected_child_resamples_from_the_residual_distribution(self):
        tree = StaticTree(1, 1)
        tokens = torch.tensor([2])                                          # p(2) = 0: always rejected
        p = torch.tensor([0.5, 0.5, 0.0])
        q = torch.tensor([[0.1, 0.1, 0.8]])                                 # residual max(0, p - q) = [.4, .4, 0]
        logits = torch.log(p.clamp_min(1e-30))[None].repeat(2, 1)
        extras = torch.stack([accept(tree, tokens, q, logits, 1.0)[1] for _ in range(1000)])
        self.assertEqual(set(extras.tolist()), {0, 1})
        self.assertAlmostEqual((extras == 0).float().mean().item(), 0.5, delta=0.06)

    def test_each_node_uses_its_own_draft_row(self):
        # chain of 3. Each row of q gives its own child tiny mass (always accepted) and the other
        # children 0.4 (p/q = 0.75: accepted only sometimes). Reading the wrong row fails quickly.
        tree, v = StaticTree(1, 3), 8
        tokens = torch.tensor([0, 1, 2])
        q = torch.full((3, v), 0.04)
        for r in range(3):
            q[r, :3] = 0.4
            q[r, r] = 0.01
        q = q / q.sum(-1, keepdim=True)
        p = torch.full((4, v), 0.05)
        p[:, :3] = 0.3
        logits = torch.log(p / p.sum(-1, keepdim=True))
        for _ in range(60):
            acc, _ = accept(tree, tokens, q, logits, 1.0)
            self.assertEqual(acc, [0, 1, 2])

    def test_leaf_extra_token_comes_from_the_leaf_target_row(self):
        tree = StaticTree(1, 1)
        tokens = torch.tensor([1])
        q = torch.tensor([[0.01, 0.01, 0.98]])
        logits = torch.stack([torch.log(torch.tensor([0.1, 0.9, 0.0]).clamp_min(1e-30)), logits_from({0: 2}, 1, 3)[0]])
        acc, extra = accept(tree, tokens, q, logits, 1.0)                    # p/q = 90 -> accepted, then bonus from row 1
        self.assertEqual((acc, extra.item()), ([0], 2))


class TestAcceptIsLossless(unittest.TestCase):
    """Distribution of the emitted tokens against the target when children are drawn from q."""
    V, K, N = 3, 2, 6000

    def setUp(self):
        torch.manual_seed(0)
        v = self.V
        self.P1 = torch.tensor([0.5, 0.3, 0.2])
        self.P2 = torch.tensor([[0.2, 0.5, 0.3], [0.6, 0.1, 0.3], [0.3, 0.3, 0.4]])
        self.Q1 = torch.tensor([0.2, 0.2, 0.6])                               # a deliberately poor draft
        self.Q2 = torch.tensor([[0.7, 0.2, 0.1], [0.1, 0.1, 0.8], [0.3, 0.4, 0.3]])

    def emitted(self, pick_children):
        tree, v, k = StaticTree(self.K, 2), self.V, self.K
        out = []
        for _ in range(self.N):
            t1 = pick_children(self.Q1)
            t2 = torch.stack([pick_children(self.Q2[t]) for t in t1]).reshape(-1)
            tokens = torch.cat([t1, t2])
            q = torch.cat([self.Q1[None], self.Q2[t1]])
            logits = torch.log(torch.cat([self.P1[None], self.P2[t1], self.P1[None].repeat(k * k, 1)]))
            acc, extra = accept(tree, tokens, q, logits, 1.0)
            out.append([tokens[c].item() for c in acc] + [extra.item()])
        return out

    def tv_report(self, out):
        first = torch.bincount(torch.tensor([o[0] for o in out]), minlength=self.V).float() / len(out)
        tv_first = 0.5 * (first - self.P1).abs().sum().item()
        tv_second = []
        for x1 in range(self.V):
            nxt = [o[1] for o in out if len(o) >= 2 and o[0] == x1]
            if len(nxt) >= 500:
                emp = torch.bincount(torch.tensor(nxt), minlength=self.V).float() / len(nxt)
                tv_second.append(0.5 * (emp - self.P2[x1]).abs().sum().item())
        return tv_first, tv_second

    def test_children_sampled_from_q_give_exactly_the_target_distribution(self):
        draw = lambda q: torch.multinomial(q, self.K, replacement=True)
        tv_first, tv_second = self.tv_report(self.emitted(draw))
        self.assertLess(tv_first, 0.03)                                       # noise level is about 0.01
        self.assertGreaterEqual(len(tv_second), 2)
        self.assertTrue(all(t < 0.06 for t in tv_second), tv_second)

    @unittest.expectedFailure
    def test_top_k_children_are_lossless_at_temperature_above_zero(self):
        # KNOWN LIMITATION (architecture.md): top-k children are not sampled from q, so the proof does not apply.
        topk = lambda q: q.topk(self.K).indices
        tv_first, _ = self.tv_report(self.emitted(topk))
        self.assertLess(tv_first, 0.03)


class TestGenerate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cls.v = 20
        path = tempfile.mkdtemp()
        model = LlamaForCausalLM(LlamaConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=6,
                                             num_attention_heads=4, vocab_size=cls.v))
        model.lm_head.weight.data *= 6
        model.save_pretrained(path)
        cfg = dict(name=path, dtype="float32", device="cpu", cache_dir=None, feature_layer_ids=[0, 2, 5])
        tok = mock.Mock(eos_token_id=-1)                    # never emitted, so only max_new_tokens stops generation
        with mock.patch.object(AutoTokenizer, "from_pretrained", return_value=tok):
            cls.target = TargetLLM(cfg)
        cls.fusion, cls.draft = FeatureFusion(32), DraftModel(cls.target)

    def greedy_reference(self, ids, n):
        ref = ids.clone()
        with torch.no_grad():
            for _ in range(n):
                ref = torch.cat([ref, self.target(ref).logits[:, -1].argmax(-1, keepdim=True)], 1)
        return ref[0, ids.shape[1]:]

    def test_greedy_output_equals_plain_greedy_decoding(self):
        cfg = dict(top_k=3, depth=3, temperature=0.0, max_new_tokens=40)
        accepted_somewhere = False
        for n_prompt in (1, 4, 10):
            torch.manual_seed(n_prompt)
            ids = torch.randint(0, self.v, (1, n_prompt))
            new, lengths = generate(self.target, self.fusion, self.draft, ids, cfg)
            self.assertTrue(torch.equal(new, self.greedy_reference(ids, len(new))), f"prompt length {n_prompt}")
            accepted_somewhere |= max(lengths) > 1
        self.assertTrue(accepted_somewhere)                 # the multi-token path was exercised, not only 1 token/round

    def test_token_count_and_round_lengths_are_consistent(self):
        cfg = dict(top_k=2, depth=3, temperature=0.0, max_new_tokens=25)
        new, lengths = generate(self.target, self.fusion, self.draft, torch.randint(0, self.v, (1, 5)), cfg)
        self.assertEqual(len(new), min(25, 1 + sum(lengths)))
        self.assertTrue(all(1 <= l <= cfg["depth"] + 1 for l in lengths))

    def test_sampling_runs_and_respects_max_new_tokens(self):
        cfg = dict(top_k=3, depth=3, temperature=1.0, max_new_tokens=15)
        torch.manual_seed(0)
        new, _ = generate(self.target, self.fusion, self.draft, torch.randint(0, self.v, (1, 5)), cfg)
        self.assertEqual(len(new), 15)
        self.assertTrue(((new >= 0) & (new < self.v)).all())


if __name__ == "__main__":
    unittest.main()
