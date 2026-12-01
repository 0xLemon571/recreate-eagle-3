# Regenerate the assistant replies of ShareGPT conversations with the target model (EAGLE-3 training data):
# the user turns are kept, every reply is written by the target, turn by turn.
#
# Run from the project root, one process per GPU, then merge:
#   CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python -m src.data.regenerate --shard 0 --num-shards 2 --kv-tokens 48000
#   CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. python -m src.data.regenerate --shard 1 --num-shards 2 --kv-tokens 24000
#   PYTHONPATH=. python -m src.data.regenerate --merge --num-shards 2

import argparse
import json
import os
import random
import time

import torch
import yaml

from src.data.sharegpt import chat_prompt, encode, to_messages, trim_conversation, valid_conversation
from src.models.target_model import TargetLLM


def load_user_turns(path: str, seed: int, max_turns: int) -> list[tuple[str, list[str]]]:
    """(id, first `max_turns` user messages) of every valid ShareGPT conversation, in a seeded random order."""
    with open(path) as f:
        data = json.load(f)
    convs = []
    for d in data:
        turns = trim_conversation(d["conversations"])
        if valid_conversation(turns):
            convs.append((d["id"], [t["value"] for t in turns[0::2]][:max_turns]))
    random.Random(seed).shuffle(convs)
    return convs


def shard_path(path: str, shard: int) -> str:
    return f"{path}.shard{shard}"


@torch.no_grad()
def generate_batch(target, prompts: list[str], r: dict) -> list[tuple[str, bool]]:
    """Sample one reply per prompt. Returns (reply, finished); finished is False for replies cut off by
    max_new_tokens (no end-of-turn token)."""
    tok = target.tokenizer
    enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(target.lm_head.weight.device)
    out = target.model.generate(**enc, do_sample=True, temperature=r["temperature"], top_p=r["top_p"],
                                top_k=r["top_k"], max_new_tokens=r["max_new_tokens"], pad_token_id=tok.pad_token_id)
    new = out[:, enc.input_ids.shape[1]:]
    stops = set(target.model.generation_config.eos_token_id) | {tok.eos_token_id}
    replies = []
    for row in new.tolist():
        ends = [i for i, t in enumerate(row) if t in stops]
        replies.append((tok.decode(row[: ends[0]] if ends else row, skip_special_tokens=True).strip(), bool(ends)))
    return replies


def regenerate(cfg: dict, shard: int, num_shards: int, kv_tokens: int, target_new: int | None) -> None:
    """Stops starting new chunks after `regenerate.time_budget_min` or once `target_new` new conversations are written."""
    r, d, chat = cfg["regenerate"], cfg["data"], cfg["chat"]
    torch.manual_seed(r["seed"] + shard)
    target = TargetLLM(cfg["target_model"])
    tok = target.tokenizer
    tok.padding_side = "left"
    out_path = shard_path(d["path"], shard)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    done = set()
    if os.path.exists(out_path):
        with open(out_path) as f:
            done = {json.loads(line)["id"] for line in f if line.strip()}
    convs = [c for c in load_user_turns(d["sharegpt_path"], r["seed"], r["max_turns"])[shard::num_shards] if c[0] not in done]
    print(f"shard {shard}: {len(done)} done, {len(convs)} to go, target {target_new} new", flush=True)

    t0, n_tok, n_conv = time.time(), 0, 0
    for c0 in range(0, len(convs), r["chunk_size"]):
        if time.time() - t0 > 60 * r["time_budget_min"] or (target_new is not None and n_conv >= target_new):
            break
        chunk = convs[c0: c0 + r["chunk_size"]]
        msgs = [to_messages([], chat["system"]) for _ in chunk]
        alive = list(range(len(chunk)))
        for turn in range(max(len(u) for _, u in chunk)):
            alive = [i for i in alive if turn < len(chunk[i][1])]
            items = []
            for i in alive:
                p = chat_prompt(tok, msgs[i] + [{"role": "user", "content": chunk[i][1][turn].strip()}], chat["enable_thinking"])
                n = len(tok(p, add_special_tokens=False).input_ids)
                if n < d["max_length"]:
                    items.append((n, i, p))
            items.sort()
            alive = []
            b = 0
            while b < len(items):                                        # batches sized to the KV-cache token budget
                e = b + 1
                while e < len(items) and (e + 1 - b) * (items[e][0] + r["max_new_tokens"]) <= kv_tokens:
                    e += 1
                replies = generate_batch(target, [p for _, _, p in items[b:e]], r)
                for (_, i, _), (reply, finished) in zip(items[b:e], replies):
                    m = msgs[i] + [{"role": "user", "content": chunk[i][1][turn].strip()},
                                   {"role": "assistant", "content": reply}]
                    try:
                        n_ids = len(encode(tok, m, chat["enable_thinking"])["input_ids"])
                    except ValueError:                                  # reply breaks the chat template structure
                        continue
                    if not reply or n_ids > d["max_length"]:
                        continue                                        # would exceed max_length: end before this turn
                    msgs[i] = m
                    if finished:                                        # a cut-off reply is kept as the last turn
                        alive.append(i)
                    n_tok += len(tok(reply, add_special_tokens=False).input_ids)
                b = e
        with open(out_path, "a") as f:
            for (cid, _), m in zip(chunk, msgs):
                if len(m) > 1:
                    turns = [{"from": "human" if x["role"] == "user" else "gpt", "value": x["content"]} for x in m[1:]]
                    f.write(json.dumps({"id": cid, "conversations": turns}) + "\n")
                    n_conv += 1
        dt = time.time() - t0
        print(f"shard {shard}: {n_conv} conversations, {n_tok} reply tokens, {n_tok / dt:.0f} tok/s, {dt / 60:.1f} min",
              flush=True)


def merge(path: str, num_shards: int) -> None:
    with open(path, "w") as out:
        for s in range(num_shards):
            with open(shard_path(path, s)) as f:
                out.writelines(line for line in f if line.strip())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--kv-tokens", type=int, default=32000, help="prompt + max_new_tokens summed over a batch")
    ap.add_argument("--target-new", type=int, default=None, help="stop starting new chunks after this many new conversations")
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    if args.merge:
        merge(cfg["data"]["path"], args.num_shards)
    else:
        regenerate(cfg, args.shard, args.num_shards, args.kv_tokens, args.target_new)
