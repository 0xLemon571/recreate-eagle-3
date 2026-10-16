import contextlib
import io
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import src.training.train as tr  # noqa: E402
from test_target_model import make_target, tiny_model_dir  # noqa: E402

V = 100


class CharTokenizer:
    """One token per character (ids kept inside the tiny model's vocabulary)."""
    pad_token_id = 0

    def __call__(self, text, return_offsets_mapping=True, truncation=True, max_length=None):
        n = len(text) if max_length is None else min(len(text), max_length)
        return {"input_ids": [ord(c) % V for c in text[:n]], "offset_mapping": [(i, i + 1) for i in range(n)]}


def conversations(n):
    return [{"id": str(i), "conversations": [{"from": "human", "value": f"question {i}"},
                                             {"from": "gpt", "value": f"answer number {i} with some words"}]}
            for i in range(n)]


class TestTrainLoop(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.target = make_target(tiny_model_dir())
        cls.target.tokenizer = CharTokenizer()

    def run_train(self, n_convs=5, batch_size=2, epochs=1, save_every=2, seed=0, optimizer="adamw", depth=2):
        tmp = Path(tempfile.mkdtemp())
        (tmp / "data.json").write_text(json.dumps(conversations(n_convs)))
        cfg = {"target_model": {}, "draft": {"depth": depth},
               "data": {"path": str(tmp / "data.json"), "max_length": 400},
               "train": dict(optimizer=optimizer, lr=1e-3, betas=[0.9, 0.95], grad_clip=0.5, weight_decay=0.01,
                             batch_size=batch_size, epochs=epochs, seed=seed, checkpoint_dir=str(tmp / "ck"),
                             save_every=save_every)}
        calls = []

        def fake_optimizer(*args):                           # records the arguments, builds a real torch AdamW
            calls.append(args)
            return torch.optim.AdamW(args[1], lr=args[2], betas=tuple(args[3]), weight_decay=args[4])

        out = io.StringIO()
        with mock.patch.object(tr, "TargetLLM", return_value=self.target), \
                mock.patch.object(tr, "make_optimizer", side_effect=fake_optimizer), \
                contextlib.redirect_stdout(out):
            tr.train(cfg)
        losses = [float(m) for m in re.findall(r"loss ([0-9.]+)", out.getvalue())]
        return tmp / "ck", losses, calls, out.getvalue()

    def test_step_count_is_batches_per_epoch_times_epochs(self):
        _, losses, _, _ = self.run_train(n_convs=5, batch_size=2, epochs=1)
        self.assertEqual(len(losses), 3)                     # batches of 2, 2, 1
        _, losses, _, _ = self.run_train(n_convs=5, batch_size=2, epochs=2)
        self.assertEqual(len(losses), 6)

    def test_config_settings_reach_the_optimizer(self):
        _, _, calls, _ = self.run_train(optimizer="adamw8bit")
        (name, params, lr, betas, wd), = calls
        self.assertEqual((name, lr, betas, wd), ("adamw8bit", 1e-3, [0.9, 0.95], 0.01))

    def test_only_fusion_and_draft_parameters_are_optimised(self):
        _, _, calls, _ = self.run_train()
        params = calls[0][1]
        target_ids = {id(p) for p in self.target.parameters()}
        self.assertFalse(any(id(p) in target_ids for p in params))
        self.assertTrue(all(p.requires_grad for p in params))

    def test_checkpoints_are_saved_every_n_steps_and_hold_only_fusion_and_draft(self):
        ck, _, _, _ = self.run_train(n_convs=6, batch_size=1, save_every=2)
        files = sorted(f.name for f in ck.iterdir())
        self.assertEqual(files, ["step_2.pt", "step_4.pt", "step_6.pt"])
        state = torch.load(ck / "step_4.pt")
        self.assertEqual(set(state), {"fusion", "draft", "step"})
        self.assertEqual(state["step"], 4)
        self.assertFalse(any(k.startswith(("embed", "lm_head", "norm")) for k in state["draft"]))

    def test_same_seed_gives_identical_losses(self):
        _, a, _, _ = self.run_train(seed=3)
        _, b, _, _ = self.run_train(seed=3)
        self.assertEqual(a, b)

    def test_data_summary_is_printed(self):
        *_, text = self.run_train(n_convs=5)
        self.assertIn("5 conversations, 0 skipped", text)


if __name__ == "__main__":
    unittest.main()
