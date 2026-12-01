# EAGLE-3 feature-fusion analysis (Section 7): how much each fused layer contributes to the concatenation and to
# g = fc(concat), and whether the layers carry linearly complementary information. Uses the same conversations as
# run_pca_geometry.py (same split function, seed and filters) and reuses its ridge code.
#
#   CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 python experiments/pca_geometry/fusion_analysis.py

import argparse
import csv
import os
import sys

import torch
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_pca_geometry as R  # noqa: E402
from features import StageExtractor, block_name  # noqa: E402
from src.models.target_model import TargetLLM  # noqa: E402
from src.probing.probes import probe_splits  # noqa: E402
import svgplot as sp  # noqa: E402


def trace_cov(X: torch.Tensor) -> float:
    X = X.double()
    return float(((X - X.mean(0)) ** 2).sum(1).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(R.ROOT, "config/config.yaml"))
    ap.add_argument("--fusion_ckpt", default=os.path.join(R.ROOT, "checkpoints/qwen3_1.7b_18k/epoch_4.pt"))
    ap.add_argument("--out", default=os.path.join(HERE, "outputs"))
    ap.add_argument("--n_train", type=int, default=200)
    ap.add_argument("--n_val", type=int, default=80)
    ap.add_argument("--n_test", type=int, default=150)
    ap.add_argument("--max_tokens", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    out = args.out
    os.makedirs(f"{out}/csv", exist_ok=True)
    os.makedirs(f"{out}/plots", exist_ok=True)

    cfg = yaml.safe_load(open(args.config))
    target = TargetLLM(cfg["target_model"])
    tok, device = target.tokenizer, target.lm_head.weight.device
    ex = StageExtractor(target, args.fusion_ckpt)
    eb = ex.eagle_blocks()
    fb = [block_name(b) for b in eb]
    keep = fb + [block_name(ex.n_layers), "final_norm", "g"]
    sp_ = probe_splits(os.path.join(R.ROOT, cfg["data"]["path"]), cfg["data"]["test_fraction"], cfg["train"]["seed"],
                       0.02, args.seed)
    data = {}
    for split, n in (("train", args.n_train), ("val", args.n_val), ("test", args.n_test)):
        convs = R.load_conversations(cfg, tok, sp_[split], n, args.seed, args.max_tokens)
        data[split] = R.collect(ex, convs, device, keep)
        print(split, len(convs), sum(x.shape[0] for x in data[split]["g"]), flush=True)
    te = {k: torch.cat(v).float() for k, v in data["test"].items()}

    # (a) variance share of each fused layer inside the concatenation, (b) inside g = sum_b W_b x_b
    W = ex.fusion.fc.weight.detach().float()                    # (H, 3H)
    Hd = target.hidden_size
    rows = []
    tot_cat = sum(trace_cov(te[n]) for n in fb)
    tot_g = trace_cov(te["g"])
    for j, n in enumerate(fb):
        Wb = W[:, j * Hd:(j + 1) * Hd]
        part = (te[n].to(device) @ Wb.T).cpu()                   # W_b x_b
        rows.append({"block": n, "layer_id": eb[j] - 1, "mean_token_norm": float(te[n].norm(dim=1).mean()),
                     "trace_cov": trace_cov(te[n]), "share_of_concat_variance": trace_cov(te[n]) / tot_cat,
                     "fc_block_frobenius_norm": float(Wb.norm()),
                     "fc_block_spectral_norm": float(torch.linalg.matrix_norm(Wb, 2)),
                     "trace_cov_of_Wb_xb": trace_cov(part), "Wb_xb_variance_over_g_variance": trace_cov(part) / tot_g,
                     "mean_norm_Wb_xb": float(part.norm(dim=1).mean())})
    with open(f"{out}/csv/fusion_contributions.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()} for r in rows)
    print(rows, flush=True)

    # (c) cross-layer linear recoverability: ridge R2 of predicting representation Y from X at the SAME position
    def same_pos(st, n):
        if n == "concat":
            return [torch.cat([st[b][i] for b in fb], dim=1) for i in range(len(st["g"]))]
        return st[n]

    sources = fb + ["concat", block_name(ex.n_layers), "final_norm"]
    targets = fb + ["final_norm"]
    alphas = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]
    res = []
    for s in sources:
        for t in targets:
            if s == t:
                continue
            tr = (same_pos(data["train"], s), same_pos(data["train"], t))
            va = (same_pos(data["val"], s), same_pos(data["val"], t))
            ts = (same_pos(data["test"], s), same_pos(data["test"], t))
            fit = R.ridge_fit(*tr, device)
            best = max(((a, R.evaluate(*va, R.ridge_weights(fit, a), fit, device)["r2"]) for a in alphas),
                       key=lambda z: z[1])
            m = R.evaluate(*ts, R.ridge_weights(fit, best[0]), fit, device)
            res.append({"source": s, "target": t, "alpha": best[0], "test_r2": m["r2"],
                        "test_centered_cos": m["centered_cos"]})
            print(s, "->", t, f"R2 {m['r2']:.4f}", flush=True)
            del fit
            torch.cuda.empty_cache()
    with open(f"{out}/csv/fusion_cross_layer_recoverability.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(res[0]))
        w.writeheader()
        w.writerows({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()} for r in res)

    get = {(r["source"], r["target"]): r["test_r2"] for r in res}
    M = [[get.get((s, t), 1.0) for t in targets] for s in sources]
    d = sp.Doc(820, 520)
    sp.heatmap(d, 150, 80, 110, 50, M, sources, targets,
               "Plot 12 - Same-position linear recoverability, ridge test R2 (row -> column)", 0, 1,
               fmt_cell=lambda v: f"{v:.3f}", label_size=11)
    d.text(150, 500, "R2 < 1 on a fused layer = information that the other features do not carry linearly. "
                     "Diagonal set to 1.", 11, sp.INK2)
    d.save(f"{out}/plots/12_fusion_cross_layer_recoverability.svg")


if __name__ == "__main__":
    main()
