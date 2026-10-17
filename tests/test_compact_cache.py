import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
from transformers import AutoTokenizer, DynamicCache, LlamaConfig, LlamaForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.models.target_model import TargetLLM, compact_cache  # noqa: E402


class SmallTree:
    """Root + two levels of a binary tree: nodes 0,1 | 2,3 (kids of 0) | 4,5 (kids of 1)."""
    n = 6
    parent = [-1, -1, 0, 0, 1, 1]
    depths = torch.tensor([1, 1, 2, 2, 2, 2])

    def verify_mask(self, past: int, device) -> torch.Tensor:
        """Target mask over [root, nodes] with `past` cached tokens: (1, 1, n+1, past+n+1)."""
        m = torch.eye(self.n + 1, dtype=torch.bool)
        m[:, 0] = True
        for i in range(self.n):
            j = self.parent[i]
            while j >= 0:
                m[i + 1, j + 1] = True
                j = self.parent[j]
        return torch.cat([torch.ones(self.n + 1, past, dtype=torch.bool), m], 1)[None, None].to(device)

LAYERS, B, HEADS, D = 3, 2, 4, 8
PREFIX, BLOCK = 5, 7


def synthetic_cache(dtype=torch.float32):
    """Cache with distinguishable entries: every slot of every layer holds its own random vector."""
    cache = DynamicCache()
    for layer in range(LAYERS):
        cache.update(torch.randn(B, HEADS, PREFIX + BLOCK, D, dtype=dtype),
                     torch.randn(B, HEADS, PREFIX + BLOCK, D, dtype=dtype), layer)
    return cache


def snapshot(cache):
    return [(l.keys.clone(), l.values.clone()) for l in cache.layers]


class TestCompactCacheUnit(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.cache = synthetic_cache()
        self.before = snapshot(self.cache)

    def check(self, accepted):
        keep = list(range(PREFIX)) + [PREFIX + i for i in accepted]
        for layer, (k, v) in zip(self.cache.layers, self.before):
            self.assertTrue(torch.equal(layer.keys, k[:, :, keep]))
            self.assertTrue(torch.equal(layer.values, v[:, :, keep]))
        self.assertEqual(self.cache.get_seq_length(), PREFIX + len(accepted))

    def test_keeps_prefix_and_packs_accepted_nodes_contiguously(self):
        compact_cache(self.cache, PREFIX, torch.tensor([0, 2, 5]))
        self.check([0, 2, 5])

    def test_applies_to_every_layer_for_keys_and_values(self):
        compact_cache(self.cache, PREFIX, torch.tensor([1, 3]))
        self.assertEqual(len(self.cache.layers), LAYERS)
        self.check([1, 3])

    def test_order_of_accepted_indices_is_respected(self):
        compact_cache(self.cache, PREFIX, torch.tensor([4, 1]))     # caller supplies root-to-leaf order
        self.check([4, 1])

    def test_empty_accepted_drops_the_whole_tree_block(self):
        compact_cache(self.cache, PREFIX, torch.tensor([], dtype=torch.long))
        self.check([])

    def test_accepting_everything_changes_nothing(self):
        compact_cache(self.cache, PREFIX, torch.arange(BLOCK))
        self.check(list(range(BLOCK)))

    def test_same_indices_are_applied_to_every_batch_row(self):
        compact_cache(self.cache, PREFIX, torch.tensor([2, 3]))
        for layer, (k, _) in zip(self.cache.layers, self.before):
            for b in range(B):
                self.assertTrue(torch.equal(layer.keys[b], k[b][:, list(range(PREFIX)) + [PREFIX + 2, PREFIX + 3]]))

    def test_works_in_place_returns_none_and_leaves_accepted_tensor_alone(self):
        accepted = torch.tensor([0, 2])
        self.assertIsNone(compact_cache(self.cache, PREFIX, accepted))
        self.assertTrue(torch.equal(accepted, torch.tensor([0, 2])))

    def test_preserves_dtype(self):
        cache = synthetic_cache(torch.bfloat16)
        compact_cache(cache, PREFIX, torch.tensor([1, 2]))
        self.assertTrue(all(l.keys.dtype == l.values.dtype == torch.bfloat16 for l in cache.layers))

    def test_out_of_range_index_raises_instead_of_being_ignored(self):
        with self.assertRaises(IndexError):
            compact_cache(self.cache, PREFIX, torch.tensor([BLOCK]))

    def test_cache_stays_usable_for_further_updates(self):
        compact_cache(self.cache, PREFIX, torch.tensor([0, 1]))
        k = torch.randn(B, HEADS, 1, D)
        self.cache.update(k, k, 0)
        self.assertEqual(self.cache.layers[0].keys.shape[2], PREFIX + 2 + 1)


class TestCompactCacheWithTargetModel(unittest.TestCase):
    """The accepted path of a real tree verification, compacted, must behave like a plain linear sequence."""

    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        path = tempfile.mkdtemp()
        LlamaForCausalLM(LlamaConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=6,
                                     num_attention_heads=4, vocab_size=100)).save_pretrained(path)
        cfg = dict(name=path, dtype="float32", device="cpu", cache_dir=None, feature_layer_ids=[0, 2, 5])
        with mock.patch.object(AutoTokenizer, "from_pretrained", return_value=None):
            cls.target = TargetLLM(cfg)
        cls.tree = SmallTree()

    def run_path(self, accepted_nodes):
        """Verify prefix + tree, compact to root + accepted nodes, then decode one more token."""
        torch.manual_seed(1)
        tree, L = self.tree, 4
        prefix, root = torch.randint(0, 100, (1, L)), torch.randint(0, 100, (1,))
        nodes, new = torch.randint(0, 100, (tree.n,)), torch.randint(0, 100, (1, 1))

        cache = self.target(prefix, use_cache=True).past_key_values
        ids = torch.cat([root, nodes])[None]
        pos = (L + torch.cat([torch.zeros(1, dtype=torch.long), tree.depths]))[None]
        self.target(ids, attention_mask=tree.verify_mask(L, "cpu"), position_ids=pos,
                    past_key_values=cache, use_cache=True)

        path = torch.tensor([0] + [n + 1 for n in accepted_nodes])      # root + accepted, block-relative
        compact_cache(cache, L, path)
        self.assertEqual(cache.get_seq_length(), L + len(path))

        out = self.target(new, position_ids=torch.tensor([[L + len(path)]]), past_key_values=cache, use_cache=True)
        linear = torch.cat([prefix, root[None], nodes[accepted_nodes][None], new], 1)
        ref = self.target(linear).logits[:, -1]
        torch.testing.assert_close(out.logits[:, -1], ref, atol=1e-4, rtol=1e-4)

    def test_only_the_root_accepted(self):
        self.run_path([])

    def test_one_level_accepted(self):
        self.run_path([1])

    def test_full_path_through_the_second_branch(self):
        self.run_path([1, 4])

    def test_full_path_through_the_first_branch(self):
        self.run_path([0, 3])


if __name__ == "__main__":
    unittest.main()
