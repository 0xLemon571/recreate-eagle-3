# Train one independent linear next-token probe per layer on the frozen target (cross-entropy, AdamW, one pass
# over the probe-train conversations); `group_size` probes share each target forward, the best-validation-loss
# probe of each layer is kept
#
# Run from the project root on GPU0:
#   CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python -m src.probing.train_probes \
#       [--keys 6 22] [--lr 1e-3] [--max-steps 400] [--tag pilot_lr1e-3]

import argparse
import hashlib
import json
import math
import os
import platform
import random
import time

import torch
import torch.nn.functional as F
import transformers
import yaml
from torch.utils.data import DataLoader

from src.data.sharegpt import make_collate
from src.models.target_model import TargetLLM
from src.probing.probes import (LinearProbe, capture, gather, load_split, next_token_targets, parse_keys, probe_splits,
                                save_json, topk_correct)
from src.training.train import lr_at


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def target_counts(data, V: int) -> torch.Tensor:
    """Frequency of every next-token target x_{t+1} (assistant tokens) in `data`."""
    counts = torch.zeros(V, dtype=torch.float64)
    for item in data.items:
        y = item["input_ids"][1:][item["assistant_mask"][1:]]
        counts += torch.bincount(y, minlength=V).double()
    return counts


def split_stats(data) -> dict:
    return {"conversations": len(data), "tokens": sum(len(x["input_ids"]) for x in data.items),
            "targets": sum(int(x["assistant_mask"][1:].sum()) for x in data.items), "dropped_max_length": data.skipped}


@torch.no_grad()
def feature_stats(model, data, keys, n: int, collate, device) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Per-dimension mean and std of each key's states at target positions of the first `n` conversations."""
    loader = DataLoader(torch.utils.data.Subset(data, range(min(n, len(data)))), batch_size=8, collate_fn=collate)
    s, s2, cnt = {}, {}, 0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        valid, _ = next_token_targets(batch["input_ids"], batch["attention_mask"], batch["assistant_mask"])
        feats = capture(model, batch["input_ids"], batch["attention_mask"], keys)
        for k in keys:
            h = gather(feats[k], valid).double()
            s[k] = s.get(k, 0) + h.sum(0)
            s2[k] = s2.get(k, 0) + (h * h).sum(0)
        cnt += int(valid.sum())
    out = {}
    for k in keys:
        mu = s[k] / cnt
        sd = (s2[k] / cnt - mu * mu).clamp_min(0).sqrt()
        out[k] = (mu.float(), sd.clamp_min(1e-3 * sd.median().item()).float())   # floor for near-constant dims
    return out


@torch.no_grad()
def evaluate(model, probes: dict, loader, chunk: int, device) -> dict[str, dict]:
    """Token-weighted cross-entropy, top-1 and top-5 accuracy of each probe over all target positions."""
    keys = list(probes)
    tot = {k: torch.zeros(3, dtype=torch.float64, device=device) for k in keys}
    n = 0
    for p in probes.values():
        p.eval()
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        valid, y = next_token_targets(batch["input_ids"], batch["attention_mask"], batch["assistant_mask"])
        feats = capture(model, batch["input_ids"], batch["attention_mask"], keys)
        for k in keys:
            h = gather(feats[k], valid)
            for i in range(0, len(y), chunk):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    z = probes[k](h[i:i + chunk]).float()
                yc = y[i:i + chunk]
                tot[k] += torch.stack([F.cross_entropy(z, yc, reduction="sum"), topk_correct(z, yc, 1).sum(),
                                       topk_correct(z, yc, 5).sum()]).double()
        n += len(y)
    for p in probes.values():
        p.train()
    return {k: {"ce": v[0].item() / n, "top1": v[1].item() / n, "top5": v[2].item() / n} for k, v in tot.items()}


class LengthGroupedBatches:
    """Batches of similar-length conversations (cf. HF Trainer `group_by_length`) to cut padding in the target
    forward: shuffle, sort by length within groups of `group` batches, then shuffle the batch order. Every
    conversation is used exactly once per pass."""

    def __init__(self, lengths: list[int], batch_size: int, group: int, generator: torch.Generator):
        self.lengths, self.bs, self.group, self.gen = torch.tensor(lengths), batch_size, group, generator

    def __iter__(self):
        perm = torch.randperm(len(self.lengths), generator=self.gen)
        m = self.bs * self.group
        chunks = [c[self.lengths[c].argsort(descending=True)] for c in perm.split(m)]
        batches = [b.tolist() for c in chunks for b in c.split(self.bs)]
        return iter([batches[i] for i in torch.randperm(len(batches), generator=self.gen).tolist()])

    def __len__(self) -> int:
        return math.ceil(len(self.lengths) / self.bs)


def train_group(keys, model, train_data, val_loader, log_unigram, stats, pc: dict, lr: float, max_steps, collate,
                ckpt_dir: str, res_dir: str, device) -> None:
    t = pc["train"]
    gen = torch.Generator().manual_seed(t["seed"])
    if t.get("length_group"):
        sampler = LengthGroupedBatches([len(x["input_ids"]) for x in train_data.items], t["batch_conversations"],
                                       t["length_group"], gen)
        loader = DataLoader(train_data, batch_sampler=sampler, collate_fn=collate)
    else:
        loader = DataLoader(train_data, batch_size=t["batch_conversations"], shuffle=True, collate_fn=collate,
                            generator=gen)
    total = t["epochs"] * len(loader) if max_steps is None else min(max_steps, t["epochs"] * len(loader))
    warmup = max(2, int(t["warmup_fraction"] * total))
    V, d = log_unigram.numel(), stats[keys[0]][0].numel()
    probes, opts = {}, {}
    for k in keys:
        torch.manual_seed(t["seed"])
        p = LinearProbe(d, V).to(device)
        p.mu.copy_(stats[k][0]), p.sigma.copy_(stats[k][1])
        with torch.no_grad():
            p.linear.bias.copy_(log_unigram)                    # start at the unigram predictor (W = 0)
        probes[k] = p
        opts[k] = torch.optim.AdamW(p.linear.parameters(), lr=0.0, betas=tuple(t["betas"]),
                                    weight_decay=t["weight_decay"], fused=True)
    history = {k: {"key": k, "lr": lr, "total_steps": total, "warmup": warmup, "val": [], "train": []} for k in keys}
    best = {k: math.inf for k in keys}
    print(f"probes {keys}: {total} steps, warmup {warmup}, lr {lr:g}", flush=True)

    def validate(step):
        m = evaluate(model, probes, val_loader, t["logit_chunk"], device)
        for k in keys:
            history[k]["val"].append({"step": step, **m[k]})
            if m[k]["ce"] < best[k]:
                best[k] = m[k]["ce"]
                torch.save({"key": k, "state_dict": probes[k].state_dict(), "step": step, "val": m[k], "lr": lr},
                           os.path.join(ckpt_dir, f"probe_{k}.pt"))
        print(f"VAL step {step} " + " | ".join(f"{k}: ce {m[k]['ce']:.4f} top1 {m[k]['top1']:.4f} "
                                               f"top5 {m[k]['top5']:.4f}" for k in keys), flush=True)

    step, t0, run = 0, time.time(), {k: [0.0, 0] for k in keys}
    for epoch in range(t["epochs"]):
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            valid, y = next_token_targets(batch["input_ids"], batch["attention_mask"], batch["assistant_mask"])
            if len(y) == 0:
                continue
            feats = capture(model, batch["input_ids"], batch["attention_mask"], keys)
            cur = lr_at(step, lr, warmup, total)
            for k in keys:
                h, loss = gather(feats[k], valid), torch.zeros((), device=device)
                for i in range(0, len(y), t["logit_chunk"]):
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        z = probes[k](h[i:i + t["logit_chunk"]]).float()
                    l = F.cross_entropy(z, y[i:i + t["logit_chunk"]], reduction="sum")
                    (l / len(y)).backward()                     # mean over all targets of the batch
                    loss += l.detach()
                for g in opts[k].param_groups:
                    g["lr"] = cur
                opts[k].step()
                opts[k].zero_grad(set_to_none=True)
                run[k][0] += loss.item()
                run[k][1] += len(y)
            step += 1
            if step % 50 == 0:
                for k in keys:
                    history[k]["train"].append({"step": step, "ce": run[k][0] / run[k][1]})
                print(f"epoch {epoch} step {step}/{total} lr {cur:.2e} " +
                      " ".join(f"{k}: {run[k][0] / run[k][1]:.4f}" for k in keys) +
                      f" | {(time.time() - t0) / 60:.1f} min", flush=True)
                run = {k: [0.0, 0] for k in keys}
            if step % t["eval_every"] == 0 or step == total:
                validate(step)
            if step >= total:
                break
        if step >= total:
            break
    for k in keys:
        history[k].update(finished=True, best_val_ce=best[k], minutes=(time.time() - t0) / 60)
        save_json(history[k], os.path.join(res_dir, f"train_{k}.json"))


def main(cfg: dict, pc: dict, keys, lr, max_steps, tag: str) -> None:
    t = pc["train"]
    random.seed(t["seed"])
    torch.manual_seed(t["seed"])
    torch.backends.cuda.matmul.allow_tf32 = True
    lr = lr if lr is not None else t["lr"]
    if lr is None:
        raise ValueError("probing train.lr is not set: pass --lr or fill config/probing.yaml (see the lr pilot)")
    keys = parse_keys(keys if keys else pc["keys"])
    ckpt_dir, res_dir = os.path.join(t["checkpoint_dir"], tag), os.path.join(t["results_dir"], tag)
    os.makedirs(ckpt_dir, exist_ok=True), os.makedirs(res_dir, exist_ok=True)
    todo = [k for k in keys if not os.path.exists(os.path.join(res_dir, f"train_{k}.json"))]
    if not todo:
        print("all requested probes are already trained")
        return

    target = TargetLLM(cfg["target_model"])
    model, tok, device = target.model, target.tokenizer, target.lm_head.weight.device
    V = len(tok)                                                 # tokenizer vocabulary (lm_head has padded rows)
    d = cfg["data"]
    splits = probe_splits(d["path"], d["test_fraction"], cfg["train"]["seed"], pc["split"]["val_fraction"],
                          pc["split"]["seed"])
    split_file = os.path.join(t["results_dir"], "splits.json")
    if os.path.exists(split_file):                               # every run must see the same splits
        with open(split_file) as f:
            saved = json.load(f)
        if any(sorted(splits[s]) != saved[s] for s in splits):
            raise RuntimeError(f"splits differ from {split_file}")
    else:
        save_json({s: sorted(v) for s, v in splits.items()}, split_file)
    train_data, val_data = load_split(cfg, tok, splits["train"]), load_split(cfg, tok, splits["val"])
    if max(int(x["input_ids"].max()) for x in train_data.items + val_data.items) >= V:
        raise ValueError("token id outside the tokenizer vocabulary")
    counts = target_counts(train_data, V)
    alpha = t["unigram_alpha"]
    log_unigram = ((counts + alpha) / (counts.sum() + alpha * V)).log().float().to(device)
    torch.save({"log_unigram": log_unigram.cpu(), "alpha": alpha}, os.path.join(t["checkpoint_dir"], "unigram.pt"))

    test_data = load_split(cfg, tok, splits["test"])
    manifest = {
        "tag": tag, "lr": lr, "max_steps": max_steps, "keys": keys,
        "dataset": {"path": d["path"], "sha256": sha256(d["path"]),
                    "rows": sum(1 for line in open(d["path"]) if line.strip()),
                    "source_user_turns": d.get("sharegpt_path")},
        "splits": {"train": split_stats(train_data), "val": split_stats(val_data), "test": split_stats(test_data),
                   "dropped_sibling_conversations": len(splits["dropped_siblings"]),
                   "test_no_sibling_conversations": len(splits["test_no_sibling"]), "file": split_file},
        "preprocessing": {
            "chat_template": "tokenizer.apply_chat_template, system prompt from config chat.system",
            "enable_thinking": cfg["chat"]["enable_thinking"], "max_length": d["max_length"],
            "over_max_length": "dropped (not truncated)",
            "targets": "h_t predicts x_{t+1} for every t with x_{t+1} in the assistant mask (reply tokens and their "
                       "closing <|im_end|>); system/user turns, role headers and padding excluded",
            "split": "test = draft-training test set (split_ids, test_fraction, train.seed); conversations sharing a "
                     "ShareGPT root id with test removed; val/probe-train split by root id",
            "probe_input": "per-dimension standardization with probe-train statistics (affine, foldable into W, b)"},
        "model": {"name": cfg["target_model"]["name"], "dtype": cfg["target_model"]["dtype"],
                  "revision": getattr(model.config, "_commit_hash", None), "num_layers": model.config.num_hidden_layers,
                  "hidden_size": target.hidden_size, "vocab_size_tokenizer": V,
                  "vocab_size_lm_head": model.config.vocab_size},
        "probe_config": pc, "versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                                         "python": platform.python_version(), "gpu": torch.cuda.get_device_name()},
    }
    save_json(manifest, os.path.join(res_dir, "manifest.json"))
    print(json.dumps(manifest["splits"], indent=1), flush=True)

    collate = make_collate(tok.pad_token_id)
    val_loader = DataLoader(val_data, batch_size=t["batch_conversations"], shuffle=False, collate_fn=collate)
    stats_order = list(range(len(train_data)))
    random.Random(t["seed"]).shuffle(stats_order)
    stats_data = torch.utils.data.Subset(train_data, stats_order)
    for i in range(0, len(todo), t["group_size"]):
        group = todo[i:i + t["group_size"]]
        stats = feature_stats(model, stats_data, group, t["stats_conversations"], collate, device)
        train_group(group, model, train_data, val_loader, log_unigram, stats, pc, lr, max_steps, collate, ckpt_dir,
                    res_dir, device)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--probe-config", default="config/probing.yaml")
    ap.add_argument("--keys", nargs="*", help="probe keys (default: probing.yaml keys)")
    ap.add_argument("--lr", type=float, help="overrides probing.yaml train.lr")
    ap.add_argument("--max-steps", type=int, help="stop (and end the lr schedule) after this many steps")
    ap.add_argument("--tag", default="main", help="run name: checkpoints and results go to <dir>/<tag>")
    a = ap.parse_args()
    with open(a.config) as f, open(a.probe_config) as g:
        main(yaml.safe_load(f), yaml.safe_load(g), a.keys, a.lr, a.max_steps, a.tag)
