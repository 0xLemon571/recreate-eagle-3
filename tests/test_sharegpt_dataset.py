import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.sharegpt import ShareGPTDataset, chat_prompt, encode, make_collate, to_messages  # noqa: E402

CONV = [{"from": "human", "value": "What is 2+2?"}, {"from": "gpt", "value": " It is 4. "},
        {"from": "human", "value": "And 3+3?"}, {"from": "gpt", "value": "It is 6."}]


class TestQwenChatEncoding(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B")     # local HF cache

    def test_mask_covers_exactly_the_replies_and_their_end_tokens(self):
        e = encode(self.tok, to_messages(CONV, "SYS"), False)
        self.assertEqual(self.tok.decode(e["input_ids"][e["assistant_mask"]]), "It is 4.<|im_end|>It is 6.<|im_end|>")

    def test_training_text_continues_the_inference_prompt(self):
        """The last reply is rendered after the same non-thinking generation prompt that inference uses."""
        msgs = to_messages(CONV, "SYS")
        prompt = chat_prompt(self.tok, msgs[:-1], False)
        e = encode(self.tok, msgs, False)
        self.assertTrue(self.tok.decode(e["input_ids"]).startswith(prompt))

    def test_reply_rewritten_by_the_template_is_still_masked_by_position(self):
        conv = [{"from": "human", "value": "Q"}, {"from": "gpt", "value": "draft </think> final"},
                {"from": "human", "value": "Q2"}, {"from": "gpt", "value": "A2"}]
        e = encode(self.tok, to_messages(conv, "SYS"), False)
        # the template keeps what follows "</think>", including its leading space
        self.assertEqual(self.tok.decode(e["input_ids"][e["assistant_mask"]]), " final<|im_end|>A2<|im_end|>")

    def test_dataset_drops_samples_over_max_length_and_filters_ids(self):
        path = tempfile.mktemp(suffix=".jsonl")
        with open(path, "w") as f:
            f.write(json.dumps({"id": "a", "conversations": CONV}) + "\n")
            f.write(json.dumps({"id": "b", "conversations": [CONV[0], {"from": "gpt", "value": "x " * 400}]}) + "\n")
        ds = ShareGPTDataset(path, self.tok, 100, "SYS", False)
        self.assertEqual((len(ds), ds.skipped), (1, 1))
        self.assertEqual(len(ShareGPTDataset(path, self.tok, 100, "SYS", False, ids={"b"})), 0)

    def test_collate_right_pads(self):
        b = make_collate(0)([{"input_ids": torch.tensor([5, 6, 7]), "assistant_mask": torch.tensor([0, 1, 1]).bool()},
                             {"input_ids": torch.tensor([8]), "assistant_mask": torch.tensor([1]).bool()}])
        self.assertTrue(torch.equal(b["attention_mask"], torch.tensor([[1, 1, 1], [1, 0, 0]])))
        self.assertTrue(torch.equal(b["assistant_mask"][1], torch.tensor([True, False, False])))


if __name__ == "__main__":
    unittest.main()
