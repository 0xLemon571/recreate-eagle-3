# ShareGPT JSON -> Vicuna v1.1 prompt -> token ids, attention mask and assistant-token mask

import json

import torch
from torch.utils.data import Dataset

# Vicuna v1.1 template (FastChat): "<system> USER: <q> ASSISTANT: <a></s>USER: <q> ..."
SYSTEM = (
    "A chat between a curious user and an artificial intelligence assistant. "
    "The assistant gives helpful, detailed, and polite answers to the user's questions."
)


def build_text(turns: list[dict]) -> tuple[str, list[tuple[int, int]]]:
    """Return the full conversation text and the character spans of the assistant replies
    (reply text and its closing </s>; the "ASSISTANT:" tag itself is excluded)."""
    text, spans = SYSTEM + " ", []
    for human, gpt in zip(turns[0::2], turns[1::2]):
        text += f"USER: {human['value']} ASSISTANT:"
        start = len(text)
        text += f" {gpt['value']}</s>"
        spans.append((start, len(text)))
    return text, spans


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


class ShareGPTDataset(Dataset):
    def __init__(self, path: str, tokenizer, max_length: int):
        with open(path) as f:
            data = json.load(f)
        convs = [trim_conversation(d["conversations"]) for d in data]
        self.convs = [c for c in convs if valid_conversation(c)]
        self.skipped = len(convs) - len(self.convs)
        self.tokenizer, self.max_length = tokenizer, max_length

    def __len__(self) -> int:
        return len(self.convs)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        text, spans = build_text(self.convs[i])
        enc = self.tokenizer(
            text, return_offsets_mapping=True, truncation=True, max_length=self.max_length
        )
        starts = torch.tensor([s for s, _ in enc["offset_mapping"]])
        assistant = torch.zeros(len(starts), dtype=torch.bool)
        for a, b in spans:
            assistant |= (starts >= a) & (starts < b)
        return {"input_ids": torch.tensor(enc["input_ids"]), "assistant_mask": assistant}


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
