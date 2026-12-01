# Test-set evaluation of the layer-wise probes: cross-entropy, perplexity, top-1 and top-5 accuracy per layer, with
# the logit lens (frozen final norm + LM head on each layer) and the unigram predictor as references, 95% bootstrap
# confidence intervals over test conversations, and SVG plots of each metric against layer
#
# Run from the project root on GPU0 after src.probing.train_probes:
#   CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python -m src.probing.evaluate_probes [--tag main]

import argparse
import json
import math
import os

import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from src.data.sharegpt import make_collate
from src.models.target_model import TargetLLM
from src.probing.probes import (NORMED, LinearProbe, capture, gather, load_split, next_token_targets, parse_keys,
                                probe_splits, save_json, topk_correct)

METRICS = ["ce", "ppl", "top1", "top5"]


@torch.no_grad()
def build_cache(model, data, keys, cache_dir: str, batch_size: int, collate, device, per_pass: int = 6) -> None:
    """Hidden states at every test target position, one (N, d) bf16 file per key, plus the targets and the test
    conversation of each position. Keys are extracted `per_pass` at a time to bound host memory."""
    os.makedirs(cache_dir, exist_ok=True)
    todo = [k for k in keys if not os.path.exists(os.path.join(cache_dir, f"{k}.pt"))]
    need_targets = not os.path.exists(os.path.join(cache_dir, "targets.pt"))
    for i in range(0, len(todo), per_pass):
        group = todo[i:i + per_pass]
        feats, ys, convs = {k: [] for k in group}, [], []
        loader = DataLoader(data, batch_size=batch_size, shuffle=False, collate_fn=collate)
        for b, batch in enumerate(loader):
            batch = {k: v.to(device) for k, v in batch.items()}
            valid, y = next_token_targets(batch["input_ids"], batch["attention_mask"], batch["assistant_mask"])
            out = capture(model, batch["input_ids"], batch["attention_mask"], group)
            for k in group:
                feats[k].append(gather(out[k], valid).cpu())
            ys.append(y.cpu())
            convs.append(torch.arange(b * batch_size, b * batch_size + len(valid)).repeat_interleave(valid.sum(1).cpu()))
        for k in group:
            torch.save(torch.cat(feats[k]), os.path.join(cache_dir, f"{k}.pt"))
        if need_targets:
            torch.save({"y": torch.cat(ys), "conv": torch.cat(convs)}, os.path.join(cache_dir, "targets.pt"))
            need_targets = False
        print(f"cached {group}", flush=True)


@torch.no_grad()
def per_target(logit_fn, H: torch.Tensor, y: torch.Tensor, chunk: int = 2048) -> torch.Tensor:
    """(N, 3) cross-entropy, top-1 hit and top-5 hit at every target position."""
    rows = []
    for i in range(0, len(y), chunk):
        z, yc = logit_fn(H[i:i + chunk]).float(), y[i:i + chunk]
        rows.append(torch.stack([F.cross_entropy(z, yc, reduction="none"), topk_correct(z, yc, 1).float(),
                                 topk_correct(z, yc, 5).float()], 1))
    return torch.cat(rows)


def conv_sums(rows: torch.Tensor, conv: torch.Tensor, C: int) -> torch.Tensor:
    """(N, 3) per-target values -> (C, 4) per-conversation sums of [ce, top1, top5, n]."""
    vals = torch.cat([rows.double(), torch.ones(len(rows), 1, dtype=torch.float64, device=rows.device)], 1)
    return torch.zeros(C, 4, dtype=torch.float64, device=rows.device).index_add_(0, conv, vals)


def summarise(sums: torch.Tensor, weights: torch.Tensor) -> dict:
    """Point estimate and 95% bootstrap CI. `weights`: (R + 1, C) multiplicity of each conversation, row 0 all
    ones (the actual test set), rows 1.. bootstrap resamples."""
    agg = weights @ sums                                         # (R + 1, 4)
    ce, t1, t5 = agg[:, 0] / agg[:, 3], agg[:, 1] / agg[:, 3], agg[:, 2] / agg[:, 3]
    out = {}
    for name, v in (("ce", ce), ("ppl", ce.exp()), ("top1", t1), ("top5", t5)):
        ci = (torch.quantile(v[1:].float(), torch.tensor([0.025, 0.975], device=v.device)).tolist()
              if len(v) > 1 else None)
        out[name] = {"value": v[0].item(), "ci95": ci}
    out["targets"] = int(agg[0, 3].item())
    return out, ce[1:]


def nice_ticks(lo: float, hi: float, log: bool) -> list[float]:
    """Round tick values within [lo, hi] (in data units; log10 units when `log`)."""
    if log:
        ticks = [m * 10 ** e for e in range(math.floor(lo) - 1, math.ceil(hi) + 1) for m in (1, 2, 5)]
        ticks = [v for v in ticks if lo <= math.log10(v) <= hi]
        return ticks if len(ticks) >= 2 else [10 ** lo, 10 ** hi]
    raw = (hi - lo) / 5
    mag = 10 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)
    return [k * step for k in range(math.ceil(lo / step), math.floor(hi / step) + 1)]


def svg_plot(path: str, title: str, keys: list[str], series: dict, ref: dict, ylabel: str, log: bool,
             higher_better: bool) -> None:
    """Metric against layer: one line per method (point value, 95% CI bars), dashed horizontal reference lines.
    `series`: {name: [(value, lo, hi) per key]}; `ref`: {name: value}. Native <title> tooltips on every point.
    The axis spans the first series (with its CIs), the references, and later series on the better side; later
    points worse than that range (e.g. the logit lens at early layers) are pinned to the edge, drawn hollow and
    marked off scale in their tooltip."""
    W, Hh, ml, mr, mt, mb = 760, 470, 64, 110, 62, 74
    pw, ph = W - ml - mr, Hh - mt - mb
    f = (lambda v: math.log10(v)) if log else (lambda v: v)
    first = next(iter(series.values()))
    vals = [f(x) for p in first for x in p if x is not None] + [f(v) for v in ref.values()]
    lo, hi = min(vals), max(vals)
    later = [f(p[0]) for s in list(series.values())[1:] for p in s if p[0] is not None]
    if later:
        lo, hi = (lo, max(hi, *later)) if higher_better else (min(lo, *later), hi)
    pad = 0.05 * (hi - lo or 1)
    lo, hi = lo - pad, hi + pad
    slots = len(keys) + (NORMED in keys)                         # one empty slot sets 28n apart from layer 28
    X = lambda i: ml + pw * (i + 0.5 + (keys[i] == NORMED)) / slots
    Y = lambda v: mt + ph * (1 - (min(max(f(v), lo), hi) - lo) / (hi - lo))
    off = lambda v: not lo <= f(v) <= hi
    cls = {0: "s1", 1: "s2"}
    marker = lambda s, x, y: (f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5"' if s == 0 else
                              f'<rect x="{x - 4:.1f}" y="{y - 4:.1f}" width="8" height="8" rx="1.5"')
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {Hh}" font-family="system-ui, sans-serif" '
         f'font-size="12">',
         "<style>.bg{fill:#fcfcfb}.t1{fill:#1a1a19}.t2{fill:#5f5e5a}.grid{stroke:#e4e3de}.ax{stroke:#8d8c86}"
         ".s1{stroke:#2a78d6;fill:#2a78d6}.s2{stroke:#eb6834;fill:#eb6834}.ref{stroke:#8d8c86}"
         ".hollow{fill:#fcfcfb;stroke-width:2}"
         "@media (prefers-color-scheme: dark){.bg{fill:#1a1a19}.t1{fill:#f0efec}.t2{fill:#c3c2b7}"
         ".grid{stroke:#33332f}.s1{stroke:#3987e5;fill:#3987e5}.s2{stroke:#d95926;fill:#d95926}"
         ".hollow{fill:#1a1a19}}</style>",
         f'<rect class="bg" width="{W}" height="{Hh}"/>',
         f'<text class="t1" x="{ml}" y="22" font-size="15" font-weight="600">{title}</text>']
    # legend row under the title
    lx = ml
    for s, name in enumerate(series):
        o.append(f'{marker(s, lx + 5, 42)} class="{cls[s]}"/><text class="t1" x="{lx + 15}" y="46">{name}</text>')
        lx += 30 + 7 * len(name)
    for v in nice_ticks(lo, hi, log):
        y = Y(v)
        label = f"{v:g}" if log else f"{v:.4g}"
        o.append(f'<line class="grid" x1="{ml}" x2="{ml + pw}" y1="{y:.1f}" y2="{y:.1f}"/>'
                 f'<text class="t2" x="{ml - 8}" y="{y + 4:.1f}" text-anchor="end">{label}</text>')
    o.append(f'<text class="t2" transform="translate(16 {mt + ph / 2}) rotate(-90)" text-anchor="middle">{ylabel}'
             f'{" (log scale)" if log else ""}</text>')
    for i, k in enumerate(keys):
        if k == NORMED or int(k) % 2 == 0:
            o.append(f'<text class="t2" x="{X(i):.1f}" y="{mt + ph + 18}" text-anchor="middle">{k}</text>')
    o.append(f'<text class="t2" x="{ml + pw / 2}" y="{mt + ph + 38}" text-anchor="middle">layer (0 = embeddings; '
             f'{NORMED} = layer 28 after the final RMSNorm)</text>')
    o.append(f'<line class="ax" x1="{ml}" x2="{ml + pw}" y1="{mt + ph}" y2="{mt + ph}"/>')
    for name, v in ref.items():
        y = Y(v)
        o.append(f'<line class="ref" x1="{ml}" x2="{ml + pw}" y1="{y:.1f}" y2="{y:.1f}" stroke-dasharray="5 4" '
                 f'stroke-width="1.5"><title>{name}: {v:.4g}</title></line>'
                 f'<text class="t2" x="{ml + pw + 8}" y="{y + 4:.1f}">{name} {f"{v:.0f}" if v >= 100 else f"{v:.3g}"}</text>')
    best_note = []
    for s, (name, pts) in enumerate(series.items()):
        c = cls[s]
        idx = [i for i, p in enumerate(pts) if p[0] is not None]
        raw = [i for i in idx if keys[i] != NORMED]                 # the line joins raw layers; 28n stands alone
        o.append(f'<polyline class="{c}" style="fill:none" stroke-width="2" points="' +
                 " ".join(f"{X(i):.1f},{Y(pts[i][0]):.1f}" for i in raw) + '"/>')
        for i in idx:
            v, a, b = pts[i]
            x, y = X(i), Y(v)
            if a is not None:
                o.append(f'<line class="{c}" x1="{x:.1f}" x2="{x:.1f}" y1="{Y(a):.1f}" y2="{Y(b):.1f}" '
                         f'stroke-width="1.5"/>')
            tip = (f"{name}, layer {keys[i]}: {v:.4g}" + (f" (95% CI {a:.4g}-{b:.4g})" if a is not None else "") +
                   (" - off scale" if off(v) else ""))
            hollow = " hollow" if keys[i] == NORMED or off(v) else ""
            o.append(f'{marker(s, x, y)} class="{c}{hollow}"><title>{tip}</title>'
                     f'{"</circle>" if s == 0 else "</rect>"}')
        best = (max if higher_better else min)(idx, key=lambda i: pts[i][0])
        best_note.append(f"{name} best: layer {keys[best]}")
    o.append(f'<text class="t2" x="{ml}" y="{Hh - 22}">{"; ".join(best_note)}.</text>'
             f'<text class="t2" x="{ml}" y="{Hh - 6}">Hollow: {NORMED}, or off scale (pinned to the edge; hover for '
             f'values). Bars: 95% bootstrap CI over test conversations.</text>')
    o.append("</svg>")
    with open(path, "w") as fh:
        fh.write("\n".join(o))


@torch.no_grad()
def main(cfg: dict, pc: dict, tag: str) -> None:
    t, e = pc["train"], pc["eval"]
    keys = parse_keys(pc["keys"])
    ckpt_dir, res_dir = os.path.join(t["checkpoint_dir"], tag), os.path.join(t["results_dir"], tag)
    missing = [k for k in keys if not os.path.exists(os.path.join(ckpt_dir, f"probe_{k}.pt"))]
    if missing:
        raise FileNotFoundError(f"no trained probe for keys {missing} in {ckpt_dir}")
    target = TargetLLM(cfg["target_model"])
    model, tok, device = target.model, target.tokenizer, target.lm_head.weight.device
    V, d = len(tok), cfg["data"]
    with open(os.path.join(t["results_dir"], "splits.json")) as f:
        saved = json.load(f)
    splits = probe_splits(d["path"], d["test_fraction"], cfg["train"]["seed"], pc["split"]["val_fraction"],
                          pc["split"]["seed"])
    if any(sorted(splits[s]) != saved[s] for s in splits):
        raise RuntimeError("splits differ from the ones the probes were trained with")
    test_data = load_split(cfg, tok, splits["test"])
    with open(d["path"]) as f:                                   # ShareGPTDataset keeps file order
        order = [r["id"] for r in map(json.loads, filter(str.strip, f)) if r["id"] in splits["test"]]
    if test_data.skipped or len(order) != len(test_data):
        raise RuntimeError("test conversations were dropped; cannot align ids")
    C = len(order)
    clean = torch.tensor([i in splits["test_no_sibling"] for i in order], device=device)

    build_cache(model, test_data, keys, e["cache_dir"], e["batch_conversations"], make_collate(tok.pad_token_id),
                device)
    tg = torch.load(os.path.join(e["cache_dir"], "targets.pt"))
    y, conv = tg["y"].to(device), tg["conv"].to(device)
    g = torch.Generator(device="cpu").manual_seed(t["seed"])
    draws = torch.randint(0, C, (e["bootstrap"], C), generator=g)
    boot = torch.zeros(e["bootstrap"], C, dtype=torch.float64).scatter_add_(1, draws, torch.ones(draws.shape,
                                                                                               dtype=torch.float64))
    weights_all = torch.cat([torch.ones(1, C, dtype=torch.float64), boot]).to(device)
    # sibling-free subset: point estimate only (resampling within it is not needed for the sensitivity check)
    weights_clean = clean.double()[None]

    unigram = torch.load(os.path.join(t["checkpoint_dir"], "unigram.pt"))["log_unigram"].to(device)
    uni_rows = per_target(lambda h: unigram.expand(len(h), -1), torch.zeros(len(y), 1, device=device), y)
    uni = conv_sums(uni_rows, conv, C)
    results = {"unigram": {"all": summarise(uni, weights_all)[0], "no_sibling": summarise(uni, weights_clean)[0]}}
    norm, head = model.model.norm, model.lm_head
    probe_boot_ce = {}
    for k in keys:
        H = torch.load(os.path.join(e["cache_dir"], f"{k}.pt")).to(device)
        ck = torch.load(os.path.join(ckpt_dir, f"probe_{k}.pt"), map_location=device)
        probe = LinearProbe(H.shape[1], V).to(device)
        probe.load_state_dict(ck["state_dict"])
        probe.eval()
        lens = (lambda h: head(h)[:, :V]) if k == NORMED else (lambda h: head(norm(h))[:, :V])
        for name, fn in (("probe", lambda h: probe(h)), ("logit_lens", lens)):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                sums = conv_sums(per_target(fn, H, y), conv, C)
            res_all, boot_ce = summarise(sums, weights_all)
            results[f"{name}/{k}"] = {"all": res_all, "no_sibling": summarise(sums, weights_clean)[0]}
            if name == "probe":
                results[f"{name}/{k}"]["val_ce"], results[f"{name}/{k}"]["step"] = ck["val"]["ce"], ck["step"]
                probe_boot_ce[k] = boot_ce
        print(f"{k}: probe ce {results[f'probe/{k}']['all']['ce']['value']:.4f} top1 "
              f"{results[f'probe/{k}']['all']['top1']['value']:.4f} | lens ce "
              f"{results[f'logit_lens/{k}']['all']['ce']['value']:.4f}", flush=True)
        del H, probe

    # best layer by test CE and by top-1, and how often each layer is best across bootstrap resamples
    ce_mat = torch.stack([probe_boot_ce[k] for k in keys])
    wins = torch.bincount(ce_mat.argmin(0), minlength=len(keys)).double() / ce_mat.shape[1]
    best = {m: (max if m.startswith("top") else min)(keys, key=lambda k: results[f"probe/{k}"]["all"][m]["value"])
            for m in METRICS}
    raw_keys = [k for k in keys if k != NORMED]
    best_raw = {m: (max if m.startswith("top") else min)(raw_keys, key=lambda k: results[f"probe/{k}"]["all"][m]["value"])
                for m in METRICS}
    summary = {"tag": tag, "test_conversations": C, "test_no_sibling_conversations": int(clean.sum()),
               "test_targets": len(y), "best_probe_layer": best, "best_probe_layer_raw_residual": best_raw,
               "bootstrap_p_best_ce": {k: wins[i].item() for i, k in enumerate(keys)},
               "note": "best = most linearly decodable next token; not evidence of causal importance",
               "results": results}
    save_json(summary, os.path.join(res_dir, "metrics.json"))
    with open(os.path.join(res_dir, "metrics.csv"), "w") as f:
        f.write("method,layer,subset,ce,ce_lo,ce_hi,ppl,top1,top1_lo,top1_hi,top5,top5_lo,top5_hi,targets\n")
        for name, r in results.items():
            method, _, layer = name.partition("/")
            for sub in ("all", "no_sibling"):
                m = r[sub]
                ci = lambda x: [f"{c:.6g}" for c in m[x]["ci95"]] if m[x]["ci95"] else ["", ""]
                f.write(",".join([method, layer, sub, f"{m['ce']['value']:.6g}", *ci("ce"),
                                  f"{m['ppl']['value']:.6g}", f"{m['top1']['value']:.6g}", *ci("top1"),
                                  f"{m['top5']['value']:.6g}", *ci("top5"), str(m["targets"])]) + "\n")

    labels = {"ce": ("Next-token cross-entropy on the test set", "cross-entropy (nats)", False, False),
              "ppl": ("Next-token perplexity on the test set", "perplexity", True, False),
              "top1": ("Top-1 next-token accuracy on the test set", "top-1 accuracy", False, True),
              "top5": ("Top-5 next-token accuracy on the test set", "top-5 accuracy", False, True)}
    for m, (title, ylabel, log, hb) in labels.items():
        series = {name: [(results[f"{key}/{k}"]["all"][m]["value"], *(results[f"{key}/{k}"]["all"][m]["ci95"]
                                                                      if key == "probe" else (None, None)))
                         for k in keys]
                  for name, key in (("linear probe", "probe"), ("logit lens", "logit_lens"))}
        svg_plot(os.path.join(res_dir, f"{m}_vs_layer.svg"), title, keys, series,
                 {"unigram": results["unigram"]["all"][m]["value"]}, ylabel, log, hb)
    print(json.dumps({"best_probe_layer": best, "best_probe_layer_raw_residual": best_raw}, indent=1))
    print(f"wrote {res_dir}/metrics.json, metrics.csv and *_vs_layer.svg")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--probe-config", default="config/probing.yaml")
    ap.add_argument("--tag", default="main")
    a = ap.parse_args()
    with open(a.config) as f, open(a.probe_config) as g:
        main(yaml.safe_load(f), yaml.safe_load(g), a.tag)
