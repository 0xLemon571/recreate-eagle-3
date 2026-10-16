# Benchmark evaluation on MT-bench, HumanEval, GSM8K and Alpaca: speedup over vanilla decoding and average acceptance length
#
# Run from the project root: PYTHONPATH=. python src/evaluation.py/evaluate_benchmark.py [--benchmarks gsm8k ...]

import argparse
import json
import time

import torch
import yaml

from scripts.run_generation import generate, probs
from src.data.sharegpt import SYSTEM
from src.models.draft_model import DraftModel
from src.models.feature_fusion import FeatureFusion
from src.models.target_model import TargetLLM


def _jsonl(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


# Each loader returns the user message of every benchmark item.
LOADERS = {
    "mt_bench": lambda p: [r["turns"][0] for r in _jsonl(p)],
    "humaneval": lambda p: [r["turns"][0] for r in _jsonl(p)],       # MT-bench-style file; `reference` is not used
    "gsm8k": lambda p: [r["question"] for r in _jsonl(p)],
    "alpaca": lambda p: [r["instruction"] + (f"\n\n{r['input']}" if r.get("input") else "")
                         for r in json.load(open(p))],
}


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
def vanilla_generate(target, input_ids, cfg) -> torch.Tensor:
    """Baseline: one target token per forward pass with a KV cache (no hidden states collected)."""
    temp, eos = cfg["temperature"], target.tokenizer.eos_token_id
    out = target.model(input_ids, use_cache=True)
    cache, new = out.past_key_values, []
    new.append(torch.multinomial(probs(out.logits[0, -1], temp), 1)[0])
    while len(new) < cfg["max_new_tokens"] and new[-1].item() != eos:
        out = target.model(new[-1].view(1, 1), past_key_values=cache, use_cache=True)
        new.append(torch.multinomial(probs(out.logits[0, -1], temp), 1)[0])
    new = torch.stack(new)
    stop = (new == eos).nonzero()
    return new[: stop[0, 0] + 1] if len(stop) else new


def evaluate(name, prompts, target, fusion, draft, icfg, ecfg) -> dict:
    device = target.lm_head.weight.device
    encode = lambda msg: target.tokenizer(f"{SYSTEM} USER: {msg} ASSISTANT:", return_tensors="pt").input_ids.to(device)
    measured = prompts[: ecfg["num_prompts"]]
    spec = lambda ids: generate(target, fusion, draft, ids, icfg)
    van = lambda ids: vanilla_generate(target, ids, icfg)

    for msg in prompts[: ecfg["warmup"]]:                       # warm-up, discarded
        spec(encode(msg)), van(encode(msg))

    s_tok = s_time = v_tok = v_time = same = 0
    lengths = []
    for run in ("spec", "vanilla"):
        torch.manual_seed(icfg["seed"])                         # same seed at the start of each decoder run
        outs = []
        for msg in measured:
            ids = encode(msg)
            if run == "spec":
                (new, ls), dt = _timed(lambda: spec(ids))
                s_tok, s_time = s_tok + len(new), s_time + dt
                lengths += ls
            else:
                new, dt = _timed(lambda: van(ids))
                v_tok, v_time = v_tok + len(new), v_time + dt
            outs.append(new)
        if run == "spec":
            spec_outs = outs
            print(f"[{name}] {run} {len(outs)}/{len(measured)}  {len(new)} tok  {dt:.1f}s", flush=True)
    if icfg["temperature"] == 0:
        same = sum(torch.equal(a, b) for a, b in zip(spec_outs, outs))

    mean_len = sum(lengths) / len(lengths)
    return {
        "benchmark": name,
        "num_prompts": len(measured),
        "speedup": (s_tok / s_time) / (v_tok / v_time),
        "avg_acceptance_length": mean_len,                      # tokens per target verification pass
        "acceptance_ratio": (mean_len - 1) / icfg["depth"],     # accepted draft tokens per round / depth
        "spec_tokens_per_s": s_tok / s_time,
        "vanilla_tokens_per_s": v_tok / v_time,
        "greedy_identical": f"{same}/{len(measured)}" if icfg["temperature"] == 0 else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--benchmarks", nargs="+", default=list(LOADERS), choices=list(LOADERS))
    args = ap.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    icfg, ecfg = {**cfg["inference"], "depth": cfg["draft"]["depth"]}, cfg["evaluation"]

    missing = [k for k in ("temperature", "max_new_tokens", "seed", "checkpoint") if icfg.get(k) is None]
    missing += [f"evaluation.{k}" for k in ("num_prompts", "warmup", "output_path") if ecfg.get(k) is None]
    missing += [f"evaluation.benchmarks.{b}.path" for b in args.benchmarks if ecfg["benchmarks"][b]["path"] is None]
    if missing:
        raise ValueError(f"config has no value for: {missing}")

    target = TargetLLM(cfg["target_model"])
    device = target.lm_head.weight.device
    fusion = FeatureFusion(target.hidden_size, len(target.layer_ids)).to(device)
    draft = DraftModel(target)
    ckpt = torch.load(icfg["checkpoint"], map_location=device)
    fusion.load_state_dict(ckpt["fusion"])
    draft.load_state_dict(ckpt["draft"])
    fusion.eval(), draft.eval()

    results = []
    for b in args.benchmarks:
        prompts = LOADERS[b](ecfg["benchmarks"][b]["path"])
        results.append(evaluate(b, prompts, target, fusion, draft, icfg, ecfg))
        print(json.dumps(results[-1]))
    with open(ecfg["output_path"], "w") as f:
        json.dump({"temperature": icfg["temperature"], "depth": icfg["depth"], "top_k": icfg["top_k"],
                   "results": results}, f, indent=2)


if __name__ == "__main__":
    main()
