# Training loop for the autoregressive head (Adam, gradient clipping, checkpointing)

import argparse
import os
import random

import torch
import yaml
from torch.utils.data import DataLoader

from src.data.sharegpt import ShareGPTDataset, make_collate
from src.models.draft_model import DraftModel
from src.models.feature_fusion import FeatureFusion
from src.models.target_model import TargetLLM
from src.training.loss import token_loss


def ttt_loss(target, fusion, draft, batch, num_steps: int) -> torch.Tensor:
    """Train-time test: step 1 uses [g_t ; emb(training token t+1)]; step k > 1 uses
    [a_t from step k-1 ; emb(argmax of step k-1 logits at t)]. Step k is scored with shift=k;
    the step losses are averaged. `a` is not detached between steps."""
    ids, attn, assistant = batch["input_ids"], batch["attention_mask"], batch["assistant_mask"]
    out = target(ids, attention_mask=attn)
    target_logits = out.logits[:, :-1]            # position j predicts token j + 1
    pred_mask = assistant[:, 1:]                  # so supervise j where token j + 1 is an assistant token
    feature, tokens = fusion(out.hidden_states)[:, :-1], ids[:, 1:]

    losses = []
    for k in range(1, num_steps + 1):
        a, logits = draft(feature, tokens)
        losses.append(token_loss(logits, target_logits, pred_mask, shift=k))
        feature, tokens = a, logits.argmax(-1)
    return torch.stack(losses).mean()


def make_optimizer(name: str, params, lr: float, betas, weight_decay: float):
    """`adamw`: torch AdamW (the EAGLE-3 paper). `adamw8bit`: bitsandbytes AdamW with 8-bit states,
    about 4x less optimizer memory (needed on a 16 GB GPU); an approximation of AdamW."""
    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr, betas=tuple(betas), weight_decay=weight_decay)
    if name == "adamw8bit":
        import bitsandbytes as bnb
        return bnb.optim.AdamW8bit(params, lr=lr, betas=tuple(betas), weight_decay=weight_decay)
    raise ValueError(f"train.optimizer must be 'adamw' or 'adamw8bit', got {name!r}")


def _require(section: dict, name: str, keys: list[str]) -> None:
    missing = [k for k in keys if section.get(k) is None]
    if missing:
        raise ValueError(f"config `{name}` has no value for: {missing}")


def train(cfg: dict) -> None:
    d, t = cfg["data"], cfg["train"]
    _require(d, "data", ["path", "max_length"])
    _require(t, "train", ["optimizer", "lr", "betas", "grad_clip", "weight_decay",
                          "batch_size", "epochs", "seed", "checkpoint_dir", "save_every"])
    random.seed(t["seed"])
    torch.manual_seed(t["seed"])

    target = TargetLLM(cfg["target_model"])
    device = target.lm_head.weight.device
    fusion = FeatureFusion(target.hidden_size, len(target.layer_ids)).to(device)
    draft = DraftModel(target)
    params = list(fusion.parameters()) + list(draft.parameters())  # target is frozen and not included

    data = ShareGPTDataset(d["path"], target.tokenizer, d["max_length"])
    print(f"{len(data)} conversations, {data.skipped} skipped (not alternating human/gpt)")
    loader = DataLoader(data, batch_size=t["batch_size"], shuffle=True,
                        collate_fn=make_collate(target.tokenizer.pad_token_id))
    opt = make_optimizer(t["optimizer"], params, t["lr"], t["betas"], t["weight_decay"])

    os.makedirs(t["checkpoint_dir"], exist_ok=True)
    fusion.train(), draft.train()
    step = 0
    for epoch in range(t["epochs"]):
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = ttt_loss(target, fusion, draft, batch, cfg["draft"]["depth"])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, t["grad_clip"])
            opt.step()
            step += 1
            print(f"epoch {epoch} step {step} loss {loss.item():.4f}")
            if step % t["save_every"] == 0:
                torch.save({"fusion": fusion.state_dict(), "draft": draft.state_dict(), "step": step},
                           os.path.join(t["checkpoint_dir"], f"step_{step}.pt"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/config.yaml")
    with open(ap.parse_args().config) as f:
        train(yaml.safe_load(f))
