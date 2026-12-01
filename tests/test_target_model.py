import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LlamaConfig, LlamaForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.models.draft_model import DraftModel  # noqa: E402
from src.models.feature_fusion import FeatureFusion  # noqa: E402
from src.models.target_model import TargetLLM  # noqa: E402
import src.training.train as tr  # noqa: E402

H, V = 64, 100
LAYER_IDS = [0, 2, 3]
QUANT = dict(enabled=True, quant_type="nf4", double_quant=True, compute_dtype="bfloat16")


def tiny_model_dir() -> str:
    torch.manual_seed(0)
    path = tempfile.mkdtemp()
    LlamaForCausalLM(LlamaConfig(hidden_size=H, intermediate_size=128, num_hidden_layers=4,
                                 num_attention_heads=4, vocab_size=V)).save_pretrained(path)
    return path


def make_target(path, dtype="float32", quantization=None) -> TargetLLM:
    cfg = dict(name=path, dtype=dtype, device="cpu", cache_dir=None, feature_layer_ids=LAYER_IDS)
    if quantization is not None:
        cfg["quantization"] = quantization
    with mock.patch.object(AutoTokenizer, "from_pretrained", return_value=None):
        return TargetLLM(cfg)


class TestTargetModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path = tiny_model_dir()
        cls.target = make_target(cls.path)

    def setUp(self):
        torch.manual_seed(1)
        self.ids = torch.randint(0, V, (2, 7))

    def test_weights_are_frozen_and_model_is_in_eval_mode(self):
        self.assertFalse(any(p.requires_grad for p in self.target.parameters()))
        self.assertFalse(self.target.training)

    def test_train_call_keeps_the_target_in_eval_mode(self):
        self.target.train()
        self.assertFalse(self.target.training)
        self.assertFalse(self.target.model.training)

    def test_features_are_the_outputs_of_the_requested_layers(self):
        out = self.target(self.ids)
        ref = self.target.model(self.ids, output_hidden_states=True).hidden_states   # [embeddings, layer 0, layer 1, ...]
        self.assertEqual(len(out.hidden_states), 3)
        last = len(ref) - 2
        for feat, layer in zip(out.hidden_states, LAYER_IDS):
            if layer == last:                                   # ref[last + 1] is after the final norm; feat is raw
                self.assertTrue(torch.equal(self.target.model.model.norm(feat), ref[last + 1]))
                self.assertFalse(torch.equal(feat, ref[last + 1]))
            else:
                self.assertTrue(torch.equal(feat, ref[layer + 1]))
        self.assertIn(last, LAYER_IDS)

    def test_logits_shape_and_no_cache_by_default(self):
        out = self.target(self.ids)
        self.assertEqual(out.logits.shape, (2, 7, V))
        self.assertIsNone(out.past_key_values)

    def test_invalid_layer_ids_raise(self):
        for bad in ([0, 2, 4], [-1, 1, 2]):
            cfg = dict(name=self.path, dtype="float32", device="cpu", cache_dir=None, feature_layer_ids=bad)
            with mock.patch.object(AutoTokenizer, "from_pretrained", return_value=None):
                with self.assertRaises(ValueError):
                    TargetLLM(cfg)

    def test_lm_head_embedding_and_hidden_size_are_the_models_own(self):
        self.assertIs(self.target.lm_head, self.target.model.lm_head)
        self.assertIs(self.target.embed_tokens, self.target.model.get_input_embeddings())
        self.assertEqual(self.target.hidden_size, H)

    def test_incremental_decoding_with_cache_matches_full_sequence(self):
        full = self.target(self.ids).logits
        first = self.target(self.ids[:, :4], use_cache=True)
        second = self.target(self.ids[:, 4:], past_key_values=first.past_key_values, use_cache=True)
        torch.testing.assert_close(torch.cat([first.logits, second.logits], 1), full, atol=1e-4, rtol=1e-4)

    def test_explicit_causal_4d_mask_equals_the_default(self):
        mask = torch.tril(torch.ones(7, 7, dtype=torch.bool))[None, None].expand(2, 1, 7, 7)
        torch.testing.assert_close(self.target(self.ids, attention_mask=mask).logits, self.target(self.ids).logits)


class TestQuantizationWiring(unittest.TestCase):
    """Checks what is passed to from_pretrained; no model is downloaded or quantized."""

    def load(self, quantization):
        cfg = dict(name="x", dtype="bfloat16", device="cuda", cache_dir=None, feature_layer_ids=LAYER_IDS)
        if quantization is not None:
            cfg["quantization"] = quantization
        model = mock.MagicMock()
        model.config.num_hidden_layers = 40
        with mock.patch.object(AutoTokenizer, "from_pretrained", return_value=None), \
                mock.patch.object(AutoModelForCausalLM, "from_pretrained", return_value=model) as load:
            TargetLLM(cfg)
        return load, model

    def test_enabled_requests_4bit_nf4_double_quant_with_bfloat16_compute(self):
        load, model = self.load(QUANT)
        kwargs = load.call_args.kwargs
        q = kwargs["quantization_config"]
        self.assertTrue(q.load_in_4bit)
        self.assertEqual(q.bnb_4bit_quant_type, "nf4")
        self.assertTrue(q.bnb_4bit_use_double_quant)
        self.assertEqual(q.bnb_4bit_compute_dtype, torch.bfloat16)
        self.assertEqual(kwargs["dtype"], torch.bfloat16)

    def test_enabled_places_the_model_with_device_map_and_never_calls_to(self):
        load, model = self.load(QUANT)
        self.assertEqual(load.call_args.kwargs["device_map"], {"": "cuda"})
        model.to.assert_not_called()

    def test_enabled_target_is_still_frozen_and_in_eval_mode(self):
        _, model = self.load(QUANT)
        model.requires_grad_.assert_called_once_with(False)
        model.eval.assert_called_once()

    def test_disabled_or_missing_loads_full_precision_and_moves_with_to(self):
        for quantization in (None, {}, {**QUANT, "enabled": False}):
            load, model = self.load(quantization)
            self.assertNotIn("quantization_config", load.call_args.kwargs)
            self.assertNotIn("device_map", load.call_args.kwargs)
            model.to.assert_called_once_with("cuda")

    def test_incomplete_enabled_settings_fail_instead_of_using_hidden_defaults(self):
        for missing in ("quant_type", "double_quant", "compute_dtype"):
            partial = {k: v for k, v in QUANT.items() if k != missing}
            with self.assertRaises(KeyError):
                self.load(partial)


@unittest.skipUnless(importlib.util.find_spec("bitsandbytes"), "bitsandbytes not installed")
class TestRealFourBitTarget(unittest.TestCase):
    """A real 4-bit load of a tiny model (bitsandbytes CPU backend; on a GPU machine the same code runs on CUDA)."""

    @classmethod
    def setUpClass(cls):
        cls.target = make_target(tiny_model_dir(), dtype="bfloat16", quantization=QUANT)
        cls.target.tokenizer = mock.Mock(eos_token_id=-1)

    def test_decoder_linears_are_4bit_but_head_and_embeddings_are_not(self):
        layer = self.target.model.model.layers[0]
        self.assertEqual(type(layer.self_attn.q_proj).__name__, "Linear4bit")
        self.assertEqual(type(layer.mlp.down_proj).__name__, "Linear4bit")
        self.assertEqual(type(self.target.lm_head).__name__, "Linear")
        self.assertEqual(self.target.lm_head.weight.dtype, torch.bfloat16)
        self.assertEqual(self.target.embed_tokens.weight.dtype, torch.bfloat16)

    def test_frozen_and_forward_gives_finite_bfloat16_outputs(self):
        self.assertFalse(any(p.requires_grad for p in self.target.parameters()))
        out = self.target(torch.randint(0, V, (1, 6)))
        self.assertTrue(torch.isfinite(out.logits.float()).all())
        self.assertTrue(all(h.dtype == torch.bfloat16 for h in out.hidden_states))

    def test_draft_training_step_works_and_only_draft_side_receives_gradients(self):
        fusion, draft = FeatureFusion(H), DraftModel(self.target, draft_vocab_size=V // 2)
        draft.set_vocab(torch.arange(V // 2))
        ids = torch.randint(0, V, (2, 9))
        batch = dict(input_ids=ids, attention_mask=torch.ones(2, 9, dtype=torch.long),
                     assistant_mask=torch.ones(2, 9, dtype=torch.bool))
        loss, _, _ = tr.ttt_loss(self.target, fusion, draft, batch, 3, 0.8)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(fusion.fc.weight.grad.abs().sum().item(), 0)
        self.assertGreater(draft.midlayer.self_attn.q_proj.weight.grad.abs().sum().item(), 0)
        self.assertTrue(all(p.grad is None for p in self.target.parameters()))

if __name__ == "__main__":
    unittest.main()
