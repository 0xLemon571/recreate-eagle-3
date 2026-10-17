# ShareGPT conversations -> target chat template -> token ids, attention mask and assistant-token mask

import json

import torch
from torch.utils.data import Dataset


def valid_conversation(turns: list[dict]) -> bool:
    """Strictly alternating human / gpt, starting with human, ending with a gpt reply."""
    roles = [t.get("from") for t in turns]
    return len(roles) >= 2 and len(roles) % 2 == 0 and roles == ["human", "gpt"] * (len(roles) // 2)


def trim_conversation(turns: list[dict]) -> list[dict]:
    """Many ShareGPT entries are chunks of longer chats that start at a gpt reply (or end on a
    human turn). Drop one leading gpt turn and one trailing human turn so the chunk starts at a user message."""
    if turns and turns[0].get("from") == "gpt":
        turns = turns[1:]
    if turns and turns[-1].get("from") == "human":
        turns = turns[:-1]
    return turns


def to_messages(turns: list[dict], system: str) -> list[dict]:
    """ShareGPT turns (from human / gpt) -> chat messages with the system prompt first. Contents are
    stripped because the Qwen3 template strips assistant replies when it renders them."""
    roles = {"human": "user", "gpt": "assistant"}
    return [{"role": "system", "content": system}] + [{"role": roles[t["from"]], "content": t["value"].strip()}
                                                      for t in turns]


def chat_prompt(tokenizer, messages: list[dict], enable_thinking: bool) -> str:
    """Text the target continues to write the next assistant reply (messages end with a user turn)."""
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                         enable_thinking=enable_thinking)


def build_text(tokenizer, messages: list[dict], enable_thinking: bool) -> tuple[str, list[tuple[int, int]]]:
    """Full conversation text in the target's chat template and the character spans of the assistant
    replies (reply text and its closing end-of-turn token; the role header is excluded)."""
    text = tokenizer.apply_chat_template(messages, tokenize=False, enable_thinking=enable_thinking)
    # The template may rewrite a reply (e.g. it drops anything before "</think>"), so the k-th reply is located
    # by the k-th assistant header rather than by its text. Raises ValueError if the structure does not match.
    header, think, end = "<|im_start|>assistant\n", "<think>\n\n</think>\n\n", "<|im_end|>"
    spans, cursor = [], 0
    for _ in range(sum(m["role"] == "assistant" for m in messages)):
        start = text.index(header, cursor) + len(header)
        if text.startswith(think, start):
            start += len(think)
        stop = text.index(end, start) + len(end)
        spans.append((start, stop))
        cursor = stop
    if text.find(header, cursor) != -1:
        raise ValueError("more assistant headers than assistant messages")
    return text, spans


def encode(tokenizer, messages: list[dict], enable_thinking: bool) -> dict[str, torch.Tensor]:
    """Token ids and the assistant-token mask (True for reply tokens and their end-of-turn token)."""
    text, spans = build_text(tokenizer, messages, enable_thinking)
    enc = tokenizer(text, return_offsets_mapping=True, add_special_tokens=False)
    starts = torch.tensor([s for s, _ in enc["offset_mapping"]])
    assistant = torch.zeros(len(starts), dtype=torch.bool)
    for a, b in spans:
        assistant |= (starts >= a) & (starts < b)
    return {"input_ids": torch.tensor(enc["input_ids"]), "assistant_mask": assistant}


class ShareGPTDataset(Dataset):
    """Target-regenerated conversations (JSONL of {"id", "conversations"}), encoded in the target chat
    template. As in the EAGLE-3 reference, samples longer than max_length are dropped, not truncated."""

    def __init__(self, path: str, tokenizer, max_length: int, system: str, enable_thinking: bool,
                 ids: set[str] | None = None):
        with open(path) as f:
            rows = [json.loads(line) for line in f if line.strip()]
        if ids is not None:
            rows = [r for r in rows if r["id"] in ids]
        self.items, self.skipped = [], 0
        for r in rows:
            try:
                item = encode(tokenizer, to_messages(r["conversations"], system), enable_thinking)
            except ValueError:
                self.skipped += 1
                continue
            if len(item["input_ids"]) > max_length:
                self.skipped += 1
                continue
            self.items.append(item)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        return self.items[i]


def make_collate(pad_id: int):
    """Right-pad a batch; padding is False in attention_mask and assistant_mask."""

    def collate(batch: list[dict]) -> dict[str, torch.Tensor]:
        T = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), T), pad_id, dtype=torch.long)
        attn = torch.zeros(len(batch), T, dtype=torch.long)
        assistant = torch.zeros(len(batch), T, dtype=torch.bool)
        for j, b in enumerate(batch):
            n = len(b["input_ids"])
            ids[j, :n], attn[j, :n], assistant[j, :n] = b["input_ids"], 1, b["assistant_mask"]
        return {"input_ids": ids, "attention_mask": attn, "assistant_mask": assistant}

    return collate
