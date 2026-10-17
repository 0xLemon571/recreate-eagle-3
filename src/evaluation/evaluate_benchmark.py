# Benchmark evaluation on MT-bench, HumanEval and GSM8K: speedup over vanilla decoding and average acceptance
# length, with 95% bootstrap confidence intervals over prompts
#
# Run from the project root:
#   PYTHONPATH=. python -m src.evaluation.evaluate_benchmark [--benchmarks gsm8k ...] [--checkpoint hf:<repo>] [--output f.json]

import argparse
import json
import random
import time

import torch
import yaml

from scripts.run_generation import generate, load_draft, stop_token_ids
from src.data.sharegpt import chat_prompt, to_messages
from src.models.target_model import TargetLLM


def load_questions(path: str) -> list[str]:
    """First user turn of every question (EAGLE repo format: {"question_id", "turns": [...]})."""
    with open(path) as f:
        return [json.loads(line)["turns"][0] for line in f if line.strip()]


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _timed(fn):
    _sync()
    t0 = time.perf_counter()
    out = fn()
    _sync()
    return out, time.perf_counter() - t0


@torch.no_grad()
def vanilla_generate(target, input_ids, cfg, stop_ids) -> torch.Tensor:
    """Baseline: one greedy target token per forward pass with a KV cache (no hidden states collected)."""
    out = target.model(input_ids, use_cache=True)
    cache, new = out.past_key_values, [out.logits[0, -1].argmax()]
    while len(new) < cfg["max_new_tokens"] and new[-1].item() not in stop_ids:
        out = target.model(new[-1].view(1, 1), past_key_values=cache, use_cache=True)
        new.append(out.logits[0, -1].argmax())
    return torch.stack(new)


def bootstrap_ci(pairs: list[tuple[float, float]], fn, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% percentile bootstrap over prompts of fn(resampled pairs)."""
    rng = random.Random(seed)
    stats = sorted(fn([rng.choice(pairs) for _ in pairs]) for _ in range(n))
    return stats[int(0.025 * n)], stats[int(0.975 * n) - 1]


def evaluate(name, prompts, target, fusion, draft, icfg, ecfg, chat) -> dict:
    device = target.lm_head.weight.device
    stops = stop_token_ids(target)

    def encode(msg):
        text = chat_prompt(target.tokenizer, to_messages([{"from": "human", "value": msg}], chat["system"]),
                           chat["enable_thinking"])
        return target.tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids.to(device)

    spec = lambda ids: generate(target, fusion, draft, ids, icfg, stops)
    van = lambda ids: vanilla_generate(target, ids, icfg, set(stops))
    for msg in prompts[: ecfg["warmup"]]:                       # warm-up, discarded
        spec(encode(msg)), van(encode(msg))

    rows = []
    for i, msg in enumerate(prompts[: ecfg["num_prompts"]]):
        ids = encode(msg)
        (s_new, lengths), s_dt = _timed(lambda: spec(ids))
        v_new, v_dt = _timed(lambda: van(ids))
        n = min(len(s_new), len(v_new))
        rows.append({"spec_tokens": len(s_new), "spec_time": s_dt, "rounds": len(lengths), "accepted": sum(lengths),
                     "vanilla_tokens": len(v_new), "vanilla_time": v_dt,
                     "identical": torch.equal(s_new.cpu(), v_new.cpu()),
                     "first_diff": next((j for j in range(n) if s_new[j] != v_new[j]), None if len(s_new) == len(v_new) else n)})
        print(f"[{name}] {i + 1}/{ecfg['num_prompts']}  spec {len(s_new)} tok {s_dt:.1f}s  "
              f"vanilla {len(v_new)} tok {v_dt:.1f}s  tau {sum(lengths) / len(lengths):.2f}", flush=True)

    speedup = lambda rs: (sum(r["spec_tokens"] for r in rs) / sum(r["spec_time"] for r in rs)) / \
                         (sum(r["vanilla_tokens"] for r in rs) / sum(r["vanilla_time"] for r in rs))
    tau = lambda rs: sum(r["accepted"] for r in rs) / sum(r["rounds"] for r in rs)
    return {
        "benchmark": name,
        "num_prompts": len(rows),
        "speedup": speedup(rows),
        "speedup_ci95": bootstrap_ci(rows, speedup),
        "avg_acceptance_length": tau(rows),                    # tokens per target verification pass (reference tau)
        "avg_acceptance_length_ci95": bootstrap_ci(rows, tau),
        "spec_tokens_per_s": sum(r["spec_tokens"] for r in rows) / sum(r["spec_time"] for r in rows),
        "vanilla_tokens_per_s": sum(r["vanilla_tokens"] for r in rows) / sum(r["vanilla_time"] for r in rows),
        "greedy_identical": f"{sum(r['identical'] for r in rows)}/{len(rows)}",
        "per_prompt": rows,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--benchmarks", nargs="+", default=None)
    ap.add_argument("--checkpoint", default=None, help="overrides inference.checkpoint (path or hf:<repo>)")
    ap.add_argument("--output", default=None, help="overrides evaluation.output_path")
    args = ap.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    icfg = {**cfg["inference"], "depth": cfg["draft"]["depth"]}
    ecfg = cfg["evaluation"]
    icfg["checkpoint"] = args.checkpoint or icfg["checkpoint"]
    ecfg["output_path"] = args.output or ecfg["output_path"]
    benchmarks = args.benchmarks or list(ecfg["benchmarks"])

    missing = [k for k in ("temperature", "max_new_tokens", "seed", "checkpoint", "total_token", "top_k") if icfg.get(k) is None]
    missing += [f"evaluation.{k}" for k in ("num_prompts", "warmup", "output_path") if ecfg.get(k) is None]
    missing += [f"evaluation.benchmarks.{b}.path" for b in benchmarks if ecfg["benchmarks"][b]["path"] is None]
    if missing:
        raise ValueError(f"config has no value for: {missing}")
    torch.manual_seed(icfg["seed"])

    target = TargetLLM(cfg["target_model"])
    fusion, draft = load_draft(target, cfg["draft"]["draft_vocab_size"], icfg["checkpoint"])
    results = []
    for b in benchmarks:
        results.append(evaluate(b, load_questions(ecfg["benchmarks"][b]["path"]), target, fusion, draft, icfg, ecfg,
                                cfg["chat"]))
        print(json.dumps({k: v for k, v in results[-1].items() if k != "per_prompt"}), flush=True)
    with open(ecfg["output_path"], "w") as f:
        json.dump({"checkpoint": icfg["checkpoint"], "gpu": torch.cuda.get_device_name(),
                   "temperature": icfg["temperature"], "total_token": icfg["total_token"], "depth": icfg["depth"],
                   "top_k": icfg["top_k"], "results": results}, f, indent=2)


if __name__ == "__main__":
    main()
