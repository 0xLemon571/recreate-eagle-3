# Layer-wise linear next-token probes on the frozen target: splits without sibling-chunk leakage, read-only
# hidden-state capture with early exit, next-token target alignment, and the affine probe z = W h + b

import json
import random

import torch
import torch.nn as nn

from src.data.sharegpt import ShareGPTDataset
from src.training.train import split_ids

NORMED = "28n"


def root_id(conv_id: str) -> str:
    """ShareGPT chunk id "aK7gtQT_1" -> root conversation id "aK7gtQT"."""
    return conv_id.rsplit("_", 1)[0]


def probe_splits(path: str, test_fraction: float, test_seed: int, val_fraction: float, seed: int) -> dict:
    """Test = the draft-training test set. Every conversation whose root id is in test is dropped; the remaining
    root ids are split into validation and probe-train, so no root conversation spans two splits."""
    pool, test = split_ids(path, test_fraction, test_seed)
    test_roots = {root_id(i) for i in test}
    siblings = {i for i in pool if root_id(i) in test_roots}
    pool -= siblings
    roots = sorted({root_id(i) for i in pool})
    val_roots = set(random.Random(seed).sample(roots, max(1, int(val_fraction * len(roots)))))
    val = {i for i in pool if root_id(i) in val_roots}
    # test conversations whose root has no chunk among the draft-training conversations (leakage sensitivity check)
    draft_train_roots = {root_id(i) for i in pool | siblings}
    clean_test = {i for i in test if root_id(i) not in draft_train_roots}
    return {"train": pool - val, "val": val, "test": test, "dropped_siblings": siblings, "test_no_sibling": clean_test}


def load_split(cfg: dict, tokenizer, ids: set) -> ShareGPTDataset:
    d, chat = cfg["data"], cfg["chat"]
    return ShareGPTDataset(d["path"], tokenizer, d["max_length"], chat["system"], chat["enable_thinking"], ids)


def parse_keys(keys) -> list[str]:
    return [str(k) for k in keys]


def layer_of(key: str) -> int:
    """Decoder-layer depth needed to produce the key (0 = embeddings)."""
    return int(key[:-1]) if key == NORMED else int(key)


class _Stop(Exception):
    pass


@torch.no_grad()
def capture(model, input_ids: torch.Tensor, attention_mask: torch.Tensor, keys: list[str]) -> dict[str, torch.Tensor]:
    """Hidden states of `model` (a HF *ForCausalLM) for the given keys, each (B, T, d), captured by read-only
    forward hooks. The forward stops after the deepest decoder layer needed (no LM head, no unused layers).
    Equal to output_hidden_states (tests/test_probing.py): key l <= L-1 is hidden_states[l]; key L is the raw
    output of the last layer, which output_hidden_states does not expose; "<L>n" is hidden_states[L]."""
    base = model.model
    L = len(base.layers)
    out, handles = {}, []

    def keep(key, stop):
        def hook(module, args, output):
            out[key] = output[0] if isinstance(output, tuple) else output
            if stop:
                raise _Stop

        return hook

    deepest = max(keys, key=lambda k: (layer_of(k), k == NORMED))
    for k in keys:
        stop = k == deepest
        if k == NORMED:
            if layer_of(k) != L:
                raise ValueError(f"{NORMED} needs a {layer_of(k)}-layer model, this one has {L}")
            handles.append(base.norm.register_forward_hook(keep(k, stop)))
        elif int(k) == 0:
            handles.append(base.embed_tokens.register_forward_hook(keep(k, stop)))
        else:
            handles.append(base.layers[int(k) - 1].register_forward_hook(keep(k, stop)))
    try:
        base(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    except _Stop:
        pass
    finally:
        for h in handles:
            h.remove()
    return out


def next_token_targets(input_ids: torch.Tensor, attention_mask: torch.Tensor, assistant_mask: torch.Tensor):
    """Positions t whose state h_t predicts x_{t+1}, kept when x_{t+1} is an assistant token (reply token or its
    closing <|im_end|>, the existing training format); system/user turns, role headers and padding are excluded.
    Returns the (B, T-1) bool mask over t = 0..T-2 and the targets x_{t+1} at those positions."""
    valid = assistant_mask[:, 1:] & attention_mask[:, 1:].bool() & attention_mask[:, :-1].bool()
    return valid, input_ids[:, 1:][valid]


def gather(h: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """(B, T, d) states -> (N, d) states at the target positions of `next_token_targets`."""
    return h[:, :-1][valid]


class LinearProbe(nn.Module):
    """z = W (h - mu) / sigma + b. The standardization is fixed (probe-train statistics), so the probe is an affine
    map of h: `folded()` returns the equivalent (W', b') with z = W' h + b'."""

    def __init__(self, hidden_size: int, vocab_size: int):
        super().__init__()
        self.linear = nn.Linear(hidden_size, vocab_size)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)
        self.register_buffer("mu", torch.zeros(hidden_size))
        self.register_buffer("sigma", torch.ones(hidden_size))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.linear((h.float() - self.mu) / self.sigma)

    @torch.no_grad()
    def folded(self) -> tuple[torch.Tensor, torch.Tensor]:
        W = self.linear.weight / self.sigma
        return W, self.linear.bias - W @ self.mu


def topk_correct(logits: torch.Tensor, y: torch.Tensor, k: int) -> torch.Tensor:
    return (logits.topk(k, dim=-1).indices == y[:, None]).any(-1)


def save_json(obj, path: str) -> None:
    with open(path, "w") as f:
        json.dump(obj, f, indent=1)
