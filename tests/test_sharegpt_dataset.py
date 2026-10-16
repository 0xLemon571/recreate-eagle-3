import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.sharegpt import (  # noqa: E402
    SYSTEM, ShareGPTDataset, build_text, make_collate, trim_conversation, valid_conversation)


def turn(role, text):
    return {"from": role, "value": text}


class CharTokenizer:
    """One token per character with exact offsets, so the assistant mask can be checked as text."""

    def __call__(self, text, return_offsets_mapping=True, truncation=True, max_length=None):
        n = len(text) if max_length is None else min(len(text), max_length)
        return {"input_ids": [ord(c) for c in text[:n]], "offset_mapping": [(i, i + 1) for i in range(n)]}


def dataset_from(convs, max_length=10_000):
    path = Path(tempfile.mkdtemp()) / "d.json"
    path.write_text(json.dumps([{"id": str(i), "conversations": c} for i, c in enumerate(convs)]))
    return ShareGPTDataset(str(path), CharTokenizer(), max_length)


H1, G1, H2, G2 = turn("human", "q1"), turn("gpt", "a1"), turn("human", "q2"), turn("gpt", "a2")


class TestTrimAndValid(unittest.TestCase):
    def test_leading_gpt_turn_is_dropped(self):
        self.assertEqual(trim_conversation([G1, H2, G2]), [H2, G2])

    def test_trailing_human_turn_is_dropped(self):
        self.assertEqual(trim_conversation([H1, G1, H2]), [H1, G1])

    def test_both_ends_are_trimmed(self):
        self.assertEqual(trim_conversation([G1, H2, G2, H1]), [H2, G2])

    def test_clean_conversation_is_unchanged_and_input_is_not_mutated(self):
        conv = [H1, G1, H2, G2]
        self.assertEqual(trim_conversation(conv), conv)
        conv2 = [G1, H2, G2]
        trim_conversation(conv2)
        self.assertEqual(conv2, [G1, H2, G2])

    def test_empty_conversation(self):
        self.assertEqual(trim_conversation([]), [])

    def test_only_one_leading_gpt_turn_is_dropped(self):
        self.assertFalse(valid_conversation(trim_conversation([G1, G2, H2, G1])))

    def test_validity_rules(self):
        self.assertTrue(valid_conversation([H1, G1]))
        self.assertTrue(valid_conversation([H1, G1, H2, G2]))
        for bad in ([], [H1], [G1], [G1, H1], [H1, H2], [H1, G1, H2], [H1, G1, G2, H2], [turn("system", "s"), G1]):
            self.assertFalse(valid_conversation(bad), bad)


class TestBuildText(unittest.TestCase):
    def test_vicuna_v1_1_template(self):
        text, _ = build_text([H1, G1, H2, G2])
        self.assertEqual(text, f"{SYSTEM} USER: q1 ASSISTANT: a1</s>USER: q2 ASSISTANT: a2</s>")

    def test_spans_cover_each_reply_and_its_end_token_but_not_the_assistant_tag(self):
        text, spans = build_text([H1, G1, H2, G2])
        self.assertEqual([text[a:b] for a, b in spans], [" a1</s>", " a2</s>"])


class TestDataset(unittest.TestCase):
    def test_chunk_starting_with_a_gpt_reply_is_kept_after_trimming(self):
        ds = dataset_from([[G1, H2, G2], [H1, G1]])
        self.assertEqual((len(ds), ds.skipped), (2, 0))
        ids = ds[0]["input_ids"]
        self.assertEqual("".join(chr(i) for i in ids), f"{SYSTEM} USER: q2 ASSISTANT: a2</s>")   # the dropped reply is gone

    def test_unusable_conversations_are_skipped_and_counted(self):
        ds = dataset_from([[H1, G1], [G1], [H1, G1, G2, H2], [turn("system", "s"), G1]])
        self.assertEqual((len(ds), ds.skipped), (1, 3))

    def test_assistant_mask_marks_exactly_the_reply_text_and_end_token(self):
        ds = dataset_from([[H1, G1, H2, G2]])
        item = ds[0]
        text = "".join(chr(i) for i in item["input_ids"])
        masked = "".join(c for c, m in zip(text, item["assistant_mask"].tolist()) if m)
        self.assertEqual(masked, " a1</s> a2</s>")                # no system prompt, no USER/ASSISTANT tags, no user text

    def test_truncation_limits_length_and_mask_follows(self):
        ds = dataset_from([[H1, G1, H2, G2]], max_length=len(SYSTEM) + 25)
        item = ds[0]
        self.assertEqual(len(item["input_ids"]), len(SYSTEM) + 25)
        self.assertEqual(len(item["assistant_mask"]), len(item["input_ids"]))

    def test_collate_right_pads_with_masks_false(self):
        ds = dataset_from([[H1, G1], [H1, G1, H2, G2]])
        batch = make_collate(pad_id=7)([ds[0], ds[1]])
        n0, n1 = len(ds[0]["input_ids"]), len(ds[1]["input_ids"])
        self.assertEqual(batch["input_ids"].shape, (2, n1))
        self.assertTrue((batch["input_ids"][0, n0:] == 7).all())
        self.assertEqual(batch["attention_mask"][0].tolist(), [1] * n0 + [0] * (n1 - n0))
        self.assertFalse(batch["assistant_mask"][0, n0:].any())
        self.assertEqual(batch["assistant_mask"].dtype, torch.bool)
        self.assertTrue(torch.equal(batch["input_ids"][1], ds[1]["input_ids"]))


if __name__ == "__main__":
    unittest.main()
