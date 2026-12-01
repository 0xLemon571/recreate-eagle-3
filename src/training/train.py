# EAGLE-3 draft training (reference eagle/traineagle3/main.py + cnets.py): train-time test over `ttt_steps`
# steps, AdamW with log warmup and linear decay, gradient accumulation, held-out test accuracy per step

import argparse
import json
import math
import os
import random
import time
from collections import Counter

import torch
import yaml
from torch.utils.data import DataLoader

from src.data.sharegpt import ShareGPTDataset, make_collate
from src.models.draft_model import DraftModel
from src.models.feature_fusion import FeatureFusion
from src.models.target_model import TargetLLM
from src.training.loss import accuracy, target_distribution, token_loss


def shift(x: torch.Tensor) -> torch.Tensor:
    """Move every position one step left along dim 1, zero-filling the end (reference `padding(.., left=False)`)."""
    return torch.cat([x[:, 1:], torch.zeros_like(x[:, -1:])], dim=1)


def causal_mask(attn: torch.Tensor) -> torch.Tensor:
    """(B, T) padding mask -> additive (B, 1, T, T) float32 mask: causal and no attention to padding."""
    B, T = attn.shape
    allowed = torch.ones(T, T, dtype=torch.bool, device=attn.device).tril()[None] & attn[:, None, :].bool()
    return torch.zeros(B, 1, T, T, device=attn.device).masked_fill(~allowed[:, None], torch.finfo(torch.float32).min)


def ttt_loss(target, fusion, draft, batch, steps: int, decay: float):
    """Train-time test. Step 0 uses [emb(x_{t+1}) ; g_t] and is scored against the target's distribution for
    x_{t+2}; every later step feeds back its own layer output `a` with the ground-truth tokens shifted one more
    position, attends the step-0 keys plus its own diagonal entries, and is scored one position further.
    Returns (sum_i decay**i * loss_i, [loss_i], [acc_i])."""
    ids, attn, assistant = batch["input_ids"], batch["attention_mask"], batch["assistant_mask"]
    out = target(ids, attention_mask=attn)
    p, in_vocab = target_distribution(out.logits, draft.t2d)
    hidden = fusion(out.hidden_states)                      # g_t at position t
    tokens = shift(ids)                                     # x_{t+1}
    p, in_vocab = shift(p), shift(in_vocab)                 # target's prediction at t+1, i.e. of x_{t+2}
    loss_mask = shift(shift(assistant))                     # x_{t+2} is an assistant token
    position_ids = torch.arange(ids.shape[1], device=ids.device)[None]
    mask, cache = causal_mask(attn), [[], []]
    losses, accs = [], []
    for i in range(steps):
        hidden, cache = draft.midlayer(draft.embed(tokens).to(hidden.dtype), hidden, position_ids, mask,
                                       cache=cache, ttt=True)
        logits = draft.logits(hidden)
        m = in_vocab & loss_mask
        losses.append(token_loss(logits, p, m))
        accs.append(accuracy(logits, p, m, loss_mask))
        tokens, p, in_vocab, loss_mask = shift(tokens), shift(p), shift(in_vocab), shift(loss_mask)
    total = sum(decay ** i * l for i, l in enumerate(losses))
    return total, [l.item() for l in losses], accs


def build_draft_vocab(data: ShareGPTDataset, size: int) -> torch.Tensor:
    """The `size` most frequent assistant tokens of the training data (reference scandata). If the data has fewer
    distinct tokens, the remaining slots take the lowest unused target ids so the LM head size stays fixed."""
    counts = Counter()
    for item in data.items:
        counts.update(item["input_ids"][item["assistant_mask"]].tolist())
    used = [t for t, _ in counts.most_common(size)]
    covered = sum(counts[t] for t in used) / max(sum(counts.values()), 1)
    print(f"draft vocab: {len(used)} distinct assistant tokens in the data, top-{size} cover {covered:.2%} of them")
    if len(used) < size:
        taken, fill = set(used), []
        t = 0
        while len(used) + len(fill) < size:
            if t not in taken:
                fill.append(t)
            t += 1
        used += fill
    return torch.tensor(sorted(used))


def lr_at(step: int, max_lr: float, warmup: int, total: int) -> float:
    """DeepSpeed WarmupDecayLR with its default log warmup: max_lr * log(step + 1) / log(warmup) up to `warmup`,
    then linear decay to 0 at `total`."""
    if step < warmup:
        return max_lr * math.log(step + 1) / math.log(warmup)
    return max_lr * max(0.0, (total - step) / max(1, total - warmup))


def split_ids(path: str, fraction: float, seed: int) -> tuple[set, set]:
    with open(path) as f:
        ids = sorted(json.loads(line)["id"] for line in f if line.strip())
    test = set(random.Random(seed).sample(ids, max(1, int(fraction * len(ids)))))
    return set(ids) - test, test


@torch.no_grad()
def evaluate(target, fusion, draft, loader, cfg) -> tuple[list[float], list[float]]:
    fusion.eval(), draft.eval()
    L, A = [], []
    for batch in loader:
        batch = {k: v.to(draft.d2t.device) for k, v in batch.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, ls, accs = ttt_loss(target, fusion, draft, batch, cfg["draft"]["ttt_steps"], cfg["draft"]["step_loss_decay"])
        L.append(ls), A.append(accs)
    fusion.train(), draft.train()
    mean = lambda rows: [sum(r[i] for r in rows) / len(rows) for i in range(len(rows[0]))]
    return mean(L), mean(A)


def _require(section: dict, name: str, keys: list[str]) -> None:
    missing = [k for k in keys if section.get(k) is None]
    if missing:
        raise ValueError(f"config `{name}` has no value for: {missing}")


def train(cfg: dict) -> None:
    d, t, chat = cfg["data"], cfg["train"], cfg["chat"]
    _require(d, "data", ["path", "max_length", "test_fraction"])
    _require(t, "train", ["lr", "betas", "grad_clip", "weight_decay", "micro_batch_size", "grad_accum",
                          "warmup_fraction", "epochs", "precision", "seed", "checkpoint_dir", "save_every"])
    if t["precision"] != "bf16":
        raise ValueError("train.precision: only bf16 is implemented")
    random.seed(t["seed"])
    torch.manual_seed(t["seed"])
    torch.backends.cuda.matmul.allow_tf32 = True                     # as in the reference main.py

    target = TargetLLM(cfg["target_model"])
    device = target.lm_head.weight.device
    fusion = FeatureFusion(target.hidden_size, len(target.layer_ids)).to(device)
    draft = DraftModel(target, cfg["draft"]["draft_vocab_size"])

    train_ids, test_ids = split_ids(d["path"], d["test_fraction"], t["seed"])
    if d.get("train_fraction", 1.0) < 1.0:                      # data-scaling ablation: nested subsets, same test set
        order = sorted(train_ids)
        random.Random(t["seed"]).shuffle(order)
        train_ids = set(order[: int(d["train_fraction"] * len(order))])
    tok = target.tokenizer
    train_data = ShareGPTDataset(d["path"], tok, d["max_length"], chat["system"], chat["enable_thinking"], train_ids)
    test_data = ShareGPTDataset(d["path"], tok, d["max_length"], chat["system"], chat["enable_thinking"], test_ids)
    n_tok = sum(len(x["input_ids"]) for x in train_data.items)
    print(f"train {len(train_data)} conversations ({n_tok} tokens), test {len(test_data)}, "
          f"{train_data.skipped + test_data.skipped} dropped (> max_length)")
    draft.set_vocab(build_draft_vocab(train_data, cfg["draft"]["draft_vocab_size"]))

    collate = make_collate(tok.pad_token_id)
    loader = DataLoader(train_data, batch_size=t["micro_batch_size"], shuffle=True, collate_fn=collate)
    test_loader = DataLoader(test_data, batch_size=t["micro_batch_size"], shuffle=False, collate_fn=collate)
    params = list(fusion.parameters()) + list(draft.parameters())   # target and embedding are frozen, not included
    opt = torch.optim.AdamW(params, lr=0.0, betas=tuple(t["betas"]), weight_decay=t["weight_decay"])
    total = t["epochs"] * (len(loader) // t["grad_accum"])
    warmup = max(2, int(t["warmup_fraction"] * total))
    print(f"{total} optimizer steps, warmup {warmup}")

    os.makedirs(t["checkpoint_dir"], exist_ok=True)
    save = lambda name, step, epoch: torch.save(
        {"fusion": fusion.state_dict(), "draft": draft.state_dict(), "step": step, "epoch": epoch},
        os.path.join(t["checkpoint_dir"], name))
    steps, decay = cfg["draft"]["ttt_steps"], cfg["draft"]["step_loss_decay"]
    fusion.train(), draft.train()
    step, micro, t0 = 0, 0, time.time()
    log_l, log_a = [], []
    for epoch in range(t["epochs"]):
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, ls, accs = ttt_loss(target, fusion, draft, batch, steps, decay)
            (loss / t["grad_accum"]).backward()
            log_l.append(ls), log_a.append(accs)
            micro += 1
            if micro % t["grad_accum"]:
                continue
            for g in opt.param_groups:
                g["lr"] = lr_at(step, t["lr"], warmup, total)
            torch.nn.utils.clip_grad_norm_(params, t["grad_clip"])
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 50 == 0:
                mean = lambda rows, i: sum(r[i] for r in rows) / len(rows)
                print(f"epoch {epoch} step {step}/{total} lr {opt.param_groups[0]['lr']:.2e} "
                      f"loss " + " ".join(f"{mean(log_l, i):.3f}" for i in range(steps)) +
                      " | acc " + " ".join(f"{mean(log_a, i):.3f}" for i in range(steps)) +
                      f" | {(time.time() - t0) / 60:.1f} min", flush=True)
                log_l, log_a = [], []
            if step % t["save_every"] == 0:
                save(f"step_{step}.pt", step, epoch)
        test_l, test_a = evaluate(target, fusion, draft, test_loader, cfg)
        print(f"TEST epoch {epoch} loss " + " ".join(f"{x:.3f}" for x in test_l) +
              " | acc " + " ".join(f"{x:.3f}" for x in test_a), flush=True)
        save(f"epoch_{epoch}.pt", step, epoch)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/config.yaml")
    with open(ap.parse_args().config) as f:
        train(yaml.safe_load(f))
