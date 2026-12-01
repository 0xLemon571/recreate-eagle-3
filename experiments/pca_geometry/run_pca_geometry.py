# Layer-wise PCA / feature-geometry analysis of the EAGLE-3 target (Qwen3-1.7B) and its fusion features, plus a
# next-feature linear-predictability experiment. Separate from the training code; imports it read-only.
#
#   CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 python experiments/pca_geometry/run_pca_geometry.py
#
# Outputs under experiments/pca_geometry/outputs/ (see README.md for the layout).

import argparse
import csv
import json
import math
import os
import random
import sys
import time

import torch
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from features import StageExtractor, block_name  # noqa: E402
from src.data.sharegpt import encode, to_messages  # noqa: E402
from src.models.target_model import TargetLLM  # noqa: E402
from src.probing.probes import probe_splits  # noqa: E402
import svgplot as sp  # noqa: E402

PROMPT = ("The capital of France is Paris. The capital of Germany is Berlin. The capital of Italy is Rome. "
          "The capital of Japan is Tokyo. The capital of India is New Delhi.")
VARIANTS = {"all": "all token positions", "excl0": "position 0 excluded"}


# ----------------------------------------------------------------------------------------------------------------
# PCA and geometry (float64 on CPU; the single prompt has T = 36 observations)
# ----------------------------------------------------------------------------------------------------------------

def pca(X: torch.Tensor, k: int = 2):
    """Centered PCA via SVD. X (n, d) -> coords (n, k), explained-variance ratio of all components (n-1 max)."""
    X = X.double()
    Xc = X - X.mean(0, keepdim=True)
    U, S, Vh = torch.linalg.svd(Xc, full_matrices=False)
    var = S ** 2
    evr = var / var.sum()
    return (U[:, :k] * S[:k]), evr, Vh[:k]


def participation_ratio(evr: torch.Tensor) -> float:
    """Effective dimensionality (sum l)^2 / sum l^2 of the covariance spectrum."""
    return float(evr.sum() ** 2 / (evr ** 2).sum())


def geometry(X: torch.Tensor) -> dict:
    X = X.double()
    n = X.shape[0]
    norms = X.norm(dim=1)
    Xn = X / norms[:, None]
    C = Xn @ Xn.T
    D = torch.cdist(X, X)
    iu = torch.triu_indices(n, n, 1)
    Xc = X - X.mean(0)
    Cc = (Xc / Xc.norm(dim=1, keepdim=True)) @ (Xc / Xc.norm(dim=1, keepdim=True)).T
    mean_norm = norms.mean().item()
    G = Xc @ Xc.T if X.shape[0] <= X.shape[1] else Xc.T @ Xc      # same nonzero spectrum; use the smaller one
    ev = torch.linalg.eigvalsh(G).flip(0).clamp(min=0)
    evr = ev / ev.sum()
    cons_cos = (Xn[1:] * Xn[:-1]).sum(1)
    cons_d = (X[1:] - X[:-1]).norm(dim=1)
    return {
        "n_tokens": n,
        "dim": X.shape[1],
        "mean_norm": mean_norm,
        "mean_pairwise_cos": C[iu[0], iu[1]].mean().item(),
        "mean_pairwise_centered_cos": Cc[iu[0], iu[1]].mean().item(),
        "mean_pairwise_dist": D[iu[0], iu[1]].mean().item(),
        "mean_pairwise_dist_over_norm": D[iu[0], iu[1]].mean().item() / mean_norm,
        "consec_cos": cons_cos.mean().item(),
        "consec_dist": cons_d.mean().item(),
        "consec_dist_over_norm": cons_d.mean().item() / mean_norm,
        "pc1_ev": evr[0].item(),
        "pc2_ev": evr[1].item(),
        "pc12_ev": (evr[0] + evr[1]).item(),
        "n_pc_90": int((evr.cumsum(0) < 0.9).sum().item() + 1),
        "participation_ratio": participation_ratio(evr),
        "max_abs": X.abs().max().item(),
        "max_abs_dim": int(X.abs().max(0).values.argmax().item()),
    }


def linear_cka(X: torch.Tensor, Y: torch.Tensor) -> float:
    """Linear CKA (Kornblith et al., 2019) computed with the n x n Gram form (n <= few thousand)."""
    X = X.double() - X.double().mean(0)
    Y = Y.double() - Y.double().mean(0)
    Kx, Ky = X @ X.T, Y @ Y.T
    return float((Kx * Ky).sum() / (Kx.norm() * Ky.norm()))


# ----------------------------------------------------------------------------------------------------------------
# Part A: single prompt
# ----------------------------------------------------------------------------------------------------------------

def chain_order(names):
    """Stages on the main residual path, in order; PC signs are aligned along this chain (cosmetic only)."""
    return [n for n in names if n not in ("concat", "g", "g_hnorm")]


def align_signs(coords: dict, names: list[str], ref_of: dict):
    """Flip PC1/PC2 signs so that coordinates correlate positively with the reference stage's. A PCA axis has
    no intrinsic sign, so this changes nothing but visual continuity between consecutive panels."""
    for n in names:
        r = ref_of.get(n)
        if r is None:
            continue
        for k in range(2):
            a, b = coords[n][:, k], coords[r][:, k]
            if (a * b).sum() < 0:
                coords[n][:, k] = -a


def single_prompt(ex: StageExtractor, tok, device, out: str, log):
    ids = tok(PROMPT, return_tensors="pt").input_ids.to(device)
    T = ids.shape[1]
    toks = [tok.decode([i]) for i in ids[0].tolist()]
    feats = ex(ids, verify=True)
    checks = feats.pop("_checks")
    with open(f"{out}/csv/verification_checks.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["check", "passed", "max_abs_diff"])
        w.writerows(checks)
    log(f"verification: {sum(c[1] for c in checks)}/{len(checks)} checks exact")
    if not all(c[1] for c in checks):
        log("WARNING: some verification checks failed, see csv/verification_checks.csv")
    names = ex.stage_names()
    H = {n: feats[n].float().cpu() for n in names}

    with open(f"{out}/csv/token_table.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["position", "token_id", "decoded_token", "embedding_dim"])
        for p, (i, t) in enumerate(zip(ids[0].tolist(), toks)):
            w.writerow([p, i, t, H["emb"].shape[1]])

    # PCA per stage and variant
    res = {}
    for v in VARIANTS:
        sel = list(range(T)) if v == "all" else list(range(1, T))
        coords, evrs = {}, {}
        for n in names:
            c, evr, _ = pca(H[n][sel])
            coords[n], evrs[n] = c, evr
        chain = chain_order(names)
        ref = {chain[i]: chain[i - 1] for i in range(1, len(chain))}
        ref.update({"concat": block_name(ex.eagle_blocks()[-1]), "g": "concat", "g_hnorm": "g"})
        align_signs(coords, names, ref)
        res[v] = {"sel": sel, "coords": coords, "evr": evrs,
                  "geom": {n: geometry(H[n][sel]) for n in names}}

    with open(f"{out}/csv/pca_coordinates.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stage", "variant", "position", "token_id", "token", "pc1", "pc2", "feature_dim",
                    "pc1_ev", "pc2_ev", "pc12_ev"])
        for v, r in res.items():
            for n in names:
                e = r["evr"][n]
                for j, p in enumerate(r["sel"]):
                    w.writerow([n, v, p, ids[0, p].item(), toks[p], f"{r['coords'][n][j, 0]:.6g}",
                                f"{r['coords'][n][j, 1]:.6g}", H[n].shape[1], f"{e[0]:.6f}", f"{e[1]:.6f}",
                                f"{e[0] + e[1]:.6f}"])
    keys = list(res["all"]["geom"]["emb"].keys())
    with open(f"{out}/csv/geometry_single_prompt.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stage", "variant"] + keys + ["pos0_norm_over_median_norm_rest"])
        for v, r in res.items():
            for n in names:
                nr = H[n].norm(dim=1)
                w.writerow([n, v] + [f"{r['geom'][n][k]:.6g}" for k in keys] +
                           [f"{(nr[0] / nr[1:].median()).item():.4g}"])

    plots_single(ex, names, H, res, toks, T, out)
    trajectory(ex, H, toks, T, out)
    return names, H, res, toks


def plot_pca_file(path, panels, title, subtitle, toks, T, w=1180, h=640, label_size=10):
    """panels: list of (coords, positions, evr, panel_title); side by side."""
    d = sp.Doc(w, h)
    d.text(24, 30, title, 17, weight="600")
    d.text(24, 50, subtitle, 12, sp.INK2)
    k = len(panels)
    pw = (w - 70 - 70 * k) / k
    for i, (c, pos, evr, pt) in enumerate(panels):
        sp.pca_panel(d, 80 + i * (pw + 70), 90, pw, h - 150, c.tolist(), [toks[p] for p in pos], pos, evr.tolist(),
                     pt, label_size=label_size, point_r=5, n_pos_total=T)
    d.text(24, h - 12, "Point colour: token position (light = early, dark = late). Label: position:token. "
           "Axes use equal units. PC signs aligned to the preceding stage (cosmetic).", 10, sp.INK2)
    d.save(path)


def both_variants(res, n):
    return [(res[v]["coords"][n], res[v]["sel"], res[v]["evr"][n], VARIANTS[v]) for v in VARIANTS]


def plots_single(ex, names, H, res, toks, T, out):
    dims = {n: H[n].shape[1] for n in names}
    plot_pca_file(f"{out}/plots/01_token_embedding_pca.svg", both_variants(res, "emb"),
                  "Plot 1 - Token embeddings (embed_tokens lookup output)",
                  f"{T} token positions, d = {dims['emb']}; PCA fitted independently per panel", toks, T)
    p2 = [(res["all"]["coords"][n], res["all"]["sel"], res["all"]["evr"][n], t) for n, t in
          [("emb", "token embedding lookup"), ("in_B1", "input entering block 1 (pre-hook)"),
           ("in_B1_ln", "block 1 input_layernorm(input)")]]
    plot_pca_file(f"{out}/plots/02_block1_input_pca.svg", p2,
                  "Plot 2 - Representation entering decoder block 1 vs token embeddings",
                  "Qwen3 adds no positional vector (RoPE acts on q/k inside attention): input == embedding exactly "
                  "(verified, max |diff| = 0). Right: RMSNorm-ed input read by block 1's attention.", toks, T,
                  w=1500)
    os.makedirs(f"{out}/plots/blocks", exist_ok=True)
    for b in range(1, ex.n_layers + 1):
        n = block_name(b)
        tag = " (EAGLE-3 fusion feature)" if b in ex.eagle_blocks() else ""
        plot_pca_file(f"{out}/plots/blocks/block_{b:02d}_pca.svg", both_variants(res, n),
                      f"Plot 3 - Output of decoder block {b} of {ex.n_layers}{tag}",
                      f"Raw residual-stream output after both residual adds (forward hook on layers[{b - 1}]), "
                      f"d = {dims[n]}; independent PCA per panel", toks, T)
    for v in VARIANTS:
        dashboard(ex, res[v], toks, T, f"{out}/plots/04_dashboard_all_blocks_{v}.svg", VARIANTS[v])
    plot_pca_file(f"{out}/plots/05_final_norm_pca.svg", both_variants(res, "final_norm"),
                  "Plot 5 - Final normalised hidden state (model.norm output, LM-head input)",
                  f"d = {dims['final_norm']}; equals HF hidden_states[{ex.n_layers}] (verified)", toks, T)
    eb = ex.eagle_blocks()
    stages = [(block_name(b), f"block {b} (layer_id {b - 1})") for b in eb] + [("concat", f"concat, d = {dims['concat']}")]
    if "g" in names:
        stages += [("g", "g = fc(concat), d = 2048"), ("g_hnorm", "hidden_norm(g): draft-layer input")]
    for v in VARIANTS:
        d = sp.Doc(1500, 1000)
        d.text(24, 30, f"Plot 6 - EAGLE-3 fusion features ({VARIANTS[v]})", 17, weight="600")
        d.text(24, 50, f"feature_layer_ids {list(ex.layer_ids)} (0-based) = outputs of blocks {eb}; concatenated "
                       "exactly as FeatureFusion; g uses the trained fc of checkpoints/qwen3_1.7b_18k/epoch_4.pt", 12,
               sp.INK2)
        for i, (n, t) in enumerate(stages):
            r, c = divmod(i, 3)
            sp.pca_panel(d, 80 + c * 480, 100 + r * 450, 390, 360, res[v]["coords"][n].tolist(),
                         [toks[p] for p in res[v]["sel"]], res[v]["sel"], res[v]["evr"][n].tolist(), t,
                         label_size=8, n_pos_total=T)
        d.save(f"{out}/plots/06_eagle3_fusion_pca_{v}.svg")
    ev_progression(ex, names, res, out)
    geometry_plots(ex, names, res, out)


def dashboard(ex, r, toks, T, path, vdesc):
    cols, rows = 7, math.ceil(ex.n_layers / 7)
    pw, ph, gx, gy = 300, 250, 85, 95
    d = sp.Doc(int(cols * (pw + gx) + 40), int(rows * (ph + gy) + 110))
    d.text(24, 30, f"Plot 4 - Layer-wise PCA dashboard, all {ex.n_layers} decoder blocks ({vdesc})", 18, weight="600")
    d.text(24, 50, "Each panel: independent 2-component PCA of that block's output over the prompt's token positions "
                   "(coordinate systems are NOT comparable across panels). Labels: position:token. "
                   f"EAGLE-3 fusion blocks {ex.eagle_blocks()} marked *.", 12, sp.INK2)
    for b in range(1, ex.n_layers + 1):
        i = b - 1
        rr, cc = divmod(i, cols)
        n = block_name(b)
        star = " *" if b in ex.eagle_blocks() else ""
        e = r["evr"][n]
        sp.pca_panel(d, 70 + cc * (pw + gx), 100 + rr * (ph + gy), pw, ph, r["coords"][n].tolist(),
                     [toks[p] for p in r["sel"]], r["sel"], e.tolist(),
                     f"Block {b}{star}  PC1+PC2 {100 * (e[0] + e[1]):.1f}%", label_size=7, point_r=3, n_pos_total=T)
    d.save(path)


def stage_axis(ex):
    """x positions for the residual-path progression: emb=0, blocks 1..N, final_norm=N+1."""
    xs = ["emb"] + [block_name(b) for b in range(1, ex.n_layers + 1)] + ["final_norm"]
    labels = ["emb"] + [str(b) for b in range(1, ex.n_layers + 1)] + ["norm"]
    return xs, labels


def ev_progression(ex, names, res, out, multi=None):
    xs, labels = stage_axis(ex)
    sets = [(res[v]["geom"], f"single prompt, {VARIANTS[v]}") for v in VARIANTS]
    if multi is not None:
        sets.append((multi, "multi-prompt test pool (positions after system prompt)"))
    d = sp.Doc(1500, 80 + 330 * len(sets))
    d.text(24, 30, "Plot 7 - Explained variance of PC1, PC2 and PC1+PC2 through the target model", 17, weight="600")
    d.text(24, 50, "Independent PCA per stage. x: emb = embedding lookup (baseline), 1..28 = decoder block outputs, "
                   "norm = final RMSNorm output. Dashed verticals: EAGLE-3 fusion blocks.", 12, sp.INK2)
    for i, (g, t) in enumerate(sets):
        ax = sp.Axes(d, 80, 90 + i * 330, 1150, 240, (-0.5, len(xs) - 0.5), (0, 1.02))
        ax.frame("representation stage", "explained variance ratio", t, xticks=list(range(len(xs))),
                 xticklabels=labels, yticks=[0, 0.2, 0.4, 0.6, 0.8, 1.0])
        for b in ex.eagle_blocks():
            X = ax.px(b)
            d.add(f"<line x1='{X}' y1='{ax.y0}' x2='{X}' y2='{ax.y0 + ax.h}' stroke='#9c9c9c' stroke-dasharray='4 3'/>")
        for key, col, lab in [("pc1_ev", sp.SERIES[0], "PC1"), ("pc2_ev", sp.SERIES[1], "PC2"),
                              ("pc12_ev", sp.SERIES[2], "PC1 + PC2")]:
            ax.line(range(len(xs)), [g[n][key] for n in xs], col, labels=labels, name=lab)
        sp.legend(d, 1250, 110 + i * 330, [("PC1", sp.SERIES[0], None), ("PC2", sp.SERIES[1], None),
                                            ("PC1 + PC2", sp.SERIES[2], None)])
    d.save(f"{out}/plots/07_explained_variance_progression.svg")


def geometry_plots(ex, names, res, out, multi=None):
    xs, labels = stage_axis(ex)
    metrics = [("mean_pairwise_cos", "mean pairwise cosine", False),
               ("mean_pairwise_centered_cos", "mean pairwise cosine after centering", False),
               ("mean_pairwise_dist", "mean pairwise Euclidean distance (log)", True),
               ("mean_pairwise_dist_over_norm", "pairwise distance / mean norm", False),
               ("consec_cos", "consecutive-token cosine", False),
               ("consec_dist", "consecutive-token Euclidean distance (log)", True),
               ("mean_norm", "mean token L2 norm (log)", True),
               ("participation_ratio", "participation ratio (effective dim.)", False)]
    d = sp.Doc(1500, 1320)
    d.text(24, 30, "Geometric measurements per stage (single prompt)", 17, weight="600")
    d.text(24, 50, "Solid: all positions. Dashed: position 0 (massive-activation token) excluded. "
                   "x as in Plot 7. Raw distances grow with the residual-stream norm; the /norm panels remove that "
                   "scale.", 12, sp.INK2)
    for i, (k, t, logy) in enumerate(metrics):
        r, c = divmod(i, 2)
        vals = [res[v]["geom"][n][k] for v in VARIANTS for n in xs]
        lo, hi = min(vals), max(vals)
        if logy:
            ylim = (10 ** math.floor(math.log10(lo)), 10 ** math.ceil(math.log10(hi)))
        else:
            pad = (hi - lo) * 0.08 + 1e-6
            ylim = (lo - pad, hi + pad)
        ax = sp.Axes(d, 90 + c * 720, 100 + r * 305, 620, 220, (-0.5, len(xs) - 0.5), ylim, logy=logy)
        ax.frame("stage", "", t, xticks=list(range(0, len(xs), 2)), xticklabels=labels[::2])
        for b in ex.eagle_blocks():
            X = ax.px(b)
            d.add(f"<line x1='{X}' y1='{ax.y0}' x2='{X}' y2='{ax.y0 + ax.h}' stroke='#9c9c9c' stroke-dasharray='4 3'/>")
        for v, dash in [("all", None), ("excl0", "5 3")]:
            ax.line(range(len(xs)), [res[v]["geom"][n][k] for n in xs], sp.SERIES[0] if v == "all" else sp.SERIES[1],
                    dash=dash, labels=labels, name=VARIANTS[v])
    sp.legend(d, 1250, 70, [("all positions", sp.SERIES[0], None), ("position 0 excluded", sp.SERIES[1], "5 3")])
    d.save(f"{out}/plots/09_geometry_metrics_single_prompt.svg")


def trajectory(ex, H, toks, T, out):
    """Plot 8. Common projection: every stage's vectors (positions 1..T-1) are divided by that stage's mean token
    norm (removes the ~100x norm growth), stacked over stages emb, B1..BN, and ONE PCA is fitted on the pooled
    rows; every (token, stage) is projected onto that shared basis. Position 0 is excluded because its massive
    activation would define the basis by itself. No per-stage centering, so drift of the mean is visible."""
    xs, labels = stage_axis(ex)
    xs = xs[:-1]
    sel = list(range(1, T))
    blocks = [H[n][sel].double() / H[n][sel].double().norm(dim=1).mean() for n in xs]
    P = torch.cat(blocks)
    mu = P.mean(0)
    _, S, Vh = torch.linalg.svd(P - mu, full_matrices=False)
    evr = (S ** 2 / (S ** 2).sum())[:2]
    proj = [((B - mu) @ Vh[:2].T) for B in blocks]                    # each (T-1, 2)
    with open(f"{out}/csv/trajectory_common_pca.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stage", "position", "token", "pc1", "pc2"])
        for n, Pj in zip(xs, proj):
            for j, p in enumerate(sel):
                w.writerow([n, p, toks[p], f"{Pj[j, 0]:.6g}", f"{Pj[j, 1]:.6g}"])
    hi = {p: sp.SERIES[i] for i, p in enumerate([5, 12, 19, 26, 34, 4, 2])}   # Paris, Berlin, Rome, Tokyo, Delhi, is, of
    d = sp.Doc(1500, 900)
    d.text(24, 30, "Plot 8 - Token trajectories through the decoder blocks in ONE common PCA basis", 17, weight="600")
    d.text(24, 50, "Basis: PCA of pooled stages emb, 1..28, each stage scaled by its mean token norm, position 0 "
                   f"excluded. Common-basis variance: PC1 {100 * evr[0]:.1f}%, PC2 {100 * evr[1]:.1f}%.", 12, sp.INK2)
    d.text(24, 66, "Grey: all tokens; colour: highlighted tokens. Circle = embedding, square = block 28.", 12, sp.INK2)
    allc = torch.stack(proj)                                           # (stages, T-1, 2)
    ax = sp.Axes(d, 80, 90, 820, 760, (allc[..., 0].min().item(), allc[..., 0].max().item()),
                 (allc[..., 1].min().item(), allc[..., 1].max().item()), equal=True)
    ax.frame("common PC1", "common PC2", "trajectories (emb -> block 28)")
    for j, p in enumerate(sel):
        col = hi.get(p, "#c8c8c8")
        wdt = 2 if p in hi else 1
        ax.line(allc[:, j, 0].tolist(), allc[:, j, 1].tolist(), col, width=wdt, markers=False)
    for j, p in enumerate(sel):
        if p in hi:
            col = hi[p]
            X0, Y0 = ax.px(allc[0, j, 0].item()), ax.py(allc[0, j, 1].item())
            X1, Y1 = ax.px(allc[-1, j, 0].item()), ax.py(allc[-1, j, 1].item())
            d.add(f"<circle cx='{X0:.1f}' cy='{Y0:.1f}' r='5' fill='{col}' stroke='#fff' stroke-width='1.5'/>")
            d.add(f"<rect x='{X1 - 5:.1f}' y='{Y1 - 5:.1f}' width='10' height='10' fill='{col}' stroke='#fff' stroke-width='1.5'/>")
            d.text(X1 + 8, Y1 + 4, f"{p}:{toks[p].strip()}", 11, sp.INK)
    # right: per-token cosine between consecutive stages (alignment-free view of where representations change)
    rows = [f"{p}:{toks[p].strip()}" for p in range(T)]
    cols = labels[1:-1]
    M = []
    for p in range(T):
        row = []
        for a, b in zip(xs[:-1], xs[1:]):
            u, v = H[a][p].double(), H[b][p].double()
            row.append(float(u @ v / (u.norm() * v.norm())))
        M.append(row)
    sp.heatmap(d, 1010, 110, 15, 19.5, M, rows, cols, "cos(stage l-1, stage l) per token", 0, 1, col_every=1,
               label_size=8)
    d.text(1010, 860, "columns: block l vs its input (block 1 vs emb).", 10, sp.INK2)
    d.text(1010, 874, "Light = large change, dark = little change.", 10, sp.INK2)
    d.save(f"{out}/plots/08_feature_trajectory.svg")
    with open(f"{out}/csv/consecutive_stage_cosine_per_token.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["position", "token"] + [f"cos_{a}_{b}" for a, b in zip(xs[:-1], xs[1:])])
        for p in range(T):
            w.writerow([p, toks[p]] + [f"{x:.6f}" for x in M[p]])


# ----------------------------------------------------------------------------------------------------------------
# Part B: multi-prompt features, multi-prompt geometry, CKA, next-feature regression
# ----------------------------------------------------------------------------------------------------------------

REG_STAGES_EXTRA = ["concat", "g"]


def load_conversations(cfg, tok, ids: set, n: int, seed: int, max_tokens: int):
    rows = []
    with open(os.path.join(ROOT, cfg["data"]["path"])) as f:
        for line in f:
            r = json.loads(line)
            if r["id"] in ids:
                rows.append(r)
    rows.sort(key=lambda r: r["id"])
    random.Random(seed).shuffle(rows)
    out = []
    start_tok = tok.convert_tokens_to_ids("<|im_start|>")
    for r in rows:
        try:
            item = encode(tok, to_messages(r["conversations"], cfg["chat"]["system"]), cfg["chat"]["enable_thinking"])
        except ValueError:
            continue
        x = item["input_ids"][:max_tokens]
        starts = (x == start_tok).nonzero().flatten().tolist()
        if len(starts) < 2 or len(x) - starts[1] < 32:
            continue
        out.append({"id": r["id"], "input_ids": x, "s": starts[1]})   # s = first token of the first user turn
        if len(out) == n:
            break
    return out


@torch.no_grad()
def collect(ex, convs, device, stages):
    """Per stage: list over conversations of (T_i - s_i, d) tensors from position s_i (first user-turn token) on.
    Stored on CPU in the model dtype (bf16, lossless for the target's own activations); g is kept in fp32."""
    store = {n: [] for n in stages}
    for c in convs:
        f = ex(c["input_ids"][None].to(device))
        for n in stages:
            x = f[n][c["s"]:]
            store[n].append(x.cpu() if n == "g" else x.to(torch.bfloat16).cpu())
    return store


def pairs(store, stage, cond_with=None):
    """Within-conversation pairs (t -> t+1). Returns X, Y lists (per conversation, not concatenated)."""
    Xs, Ys = [], []
    for i, H in enumerate(store[stage]):
        X = H[:-1]
        if cond_with is not None:
            X = torch.cat([X.float(), cond_with[i][1:].float()], dim=1)   # [H_t ; emb(x_{t+1})]
        Xs.append(X)
        Ys.append(H[1:])
    return Xs, Ys


def get_stage(store, n, eagle_blocks):
    if n == "concat":
        return [torch.cat([store[block_name(b)][i] for b in eagle_blocks], dim=1) for i in range(len(store["emb"]))]
    return store[n]


@torch.no_grad()
def ridge_fit(Xs, Ys, device, chunk=8192):
    """Sufficient statistics with per-chunk fp32 products on mean-centred data, accumulated in fp64."""
    N = sum(x.shape[0] for x in Xs)
    mx = sum(x.double().sum(0) for x in Xs) / N
    my = sum(y.double().sum(0) for y in Ys) / N
    mx, my = mx.to(device), my.to(device)
    din, dout = Xs[0].shape[1], Ys[0].shape[1]
    XtX = torch.zeros(din, din, dtype=torch.float64, device=device)
    XtY = torch.zeros(din, dout, dtype=torch.float64, device=device)
    X = torch.cat(Xs)
    Y = torch.cat(Ys)
    for a in range(0, N, chunk):
        xc = (X[a:a + chunk].to(device).double() - mx).float()
        yc = (Y[a:a + chunk].to(device).double() - my).float()
        XtX += (xc.T @ xc).double()
        XtY += (xc.T @ yc).double()
    del X, Y
    evals, V = torch.linalg.eigh(XtX / N)
    return {"mx": mx, "my": my, "evals": evals.clamp(min=0), "V": V, "VtXY": V.T @ (XtY / N), "N": N}


def ridge_weights(fit, alpha):
    lam = alpha * fit["evals"].mean()
    return (fit["V"] * (1.0 / (fit["evals"] + lam))) @ fit["VtXY"]          # (din, dout) fp64


@torch.no_grad()
def evaluate(Xs, Ys, W, fit, device, copy=False, chunk=8192):
    """Pooled metrics. W None -> mean predictor; copy -> Y_hat = X."""
    X, Y = torch.cat(Xs), torch.cat(Ys)
    N, dout = Y.shape
    sse = sst = 0.0
    cos = ccos = 0.0
    Wf = W.float() if W is not None else None
    mx, my = fit["mx"].float(), fit["my"].float()
    for a in range(0, N, chunk):
        x = X[a:a + chunk].to(device).float()
        y = Y[a:a + chunk].to(device).float()
        if copy:
            yh = x
        elif Wf is None:
            yh = my.expand_as(y)
        else:
            yh = (x - mx) @ Wf + my
        sse += ((yh - y).double() ** 2).sum().item()
        sst += ((my - y).double() ** 2).sum().item()
        cos += torch.nn.functional.cosine_similarity(yh, y, dim=1).double().sum().item()
        yc, yhc = y - my, yh - my
        ccos += torch.nn.functional.cosine_similarity(yhc, yc, dim=1, eps=1e-12).double().sum().item()
    return {"mse": sse / (N * dout), "r2": 1 - sse / sst, "cos": cos / N, "centered_cos": ccos / N, "n": N}


def next_feature(ex, tr, va, te, device, out, log, alphas):
    eb = ex.eagle_blocks()
    stages = ["emb"] + [block_name(b) for b in range(1, ex.n_layers + 1)] + ["final_norm"] + REG_STAGES_EXTRA
    rows = []
    for n in stages:
        if n == "g" and "g" not in tr:
            continue
        for variant in ["plain", "token_conditioned"]:
            if variant == "token_conditioned" and n == "emb":
                continue          # target emb(x_{t+1}) would be an input: trivially exact
            t0 = time.time()
            data = {}
            for split, st in (("train", tr), ("val", va), ("test", te)):
                S = {"emb": st["emb"]} | {n: get_stage(st, n, eb)}
                Xs, Ys = pairs(S, n, cond_with=st["emb"] if variant == "token_conditioned" else None)
                data[split] = (Xs, Ys)
            fit = ridge_fit(*data["train"], device)
            best = None
            val_scores = {}
            for a in alphas:
                W = ridge_weights(fit, a)
                m = evaluate(*data["val"], W, fit, device)
                val_scores[a] = m["r2"]
                if best is None or m["r2"] > best[1]:
                    best = (a, m["r2"], W)
            a, _, W = best
            m = evaluate(*data["test"], W, fit, device)
            mean_b = evaluate(*data["test"], None, fit, device)
            row = {"stage": n, "variant": variant, "eagle_role": eagle_role(n, eb),
                   "d_in": data["train"][0][0].shape[1], "d_out": data["train"][1][0].shape[1],
                   "n_train": fit["N"], "n_val": sum(x.shape[0] for x in data["val"][0]),
                   "n_test": m["n"], "alpha": a, "val_r2": val_scores[a],
                   "test_mse": m["mse"], "test_r2": m["r2"], "test_cos": m["cos"], "test_centered_cos": m["centered_cos"],
                   "mean_baseline_mse": mean_b["mse"], "mean_baseline_cos": mean_b["cos"]}
            if variant == "plain":
                cb = evaluate(*data["test"], None, fit, device, copy=True)
                row |= {"copy_baseline_mse": cb["mse"], "copy_baseline_r2": cb["r2"], "copy_baseline_cos": cb["cos"],
                        "copy_baseline_centered_cos": cb["centered_cos"]}
            rows.append(row)
            log(f"next-feature {n:>10} {variant:>17}: alpha {a:g} test R2 {m['r2']:.4f} cos {m['cos']:.4f} "
                f"ccos {m['centered_cos']:.4f} ({time.time() - t0:.0f}s)")
            del fit, W, data
            torch.cuda.empty_cache()
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(f"{out}/csv/next_feature_prediction.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
    return rows


def eagle_role(n, eb):
    if n in [block_name(b) for b in eb]:
        return f"EAGLE-3 fusion feature {[block_name(b) for b in eb].index(n)}"
    return {"concat": "EAGLE-3 concatenated fusion input", "g": "EAGLE-3 fused feature fc(concat)"}.get(n, "")


def plot_next_feature(ex, rows, out):
    xs, labels = stage_axis(ex)
    xs = xs + REG_STAGES_EXTRA
    labels = labels + ["cat", "g"]
    get = {(r["stage"], r["variant"]): r for r in rows}
    d = sp.Doc(1500, 1050)
    d.text(24, 30, "Plot 11 - Next-position feature predictability, linear (ridge) map H(t) -> H(t+1)", 17, weight="600")
    d.text(24, 50, "Held-out test conversations (draft test split). R2 = 1 - SSE / SSE(train-mean predictor), pooled "
                   "over dimensions. cat = EAGLE-3 concat [B2;B14;B25], g = trained fc(cat). Dashed verticals: EAGLE-3 "
                   "fusion blocks.", 12, sp.INK2)
    panels = [("test_r2", "copy_baseline_r2", "test R2 (variance explained)", (-1.0, 1.0)),
              ("test_centered_cos", "copy_baseline_centered_cos", "test cosine after subtracting train mean", (-0.2, 1.0)),
              ("test_cos", "copy_baseline_cos", "test raw cosine (inflated by the shared mean direction)", (0.0, 1.0))]
    for i, (k, kc, t, ylim) in enumerate(panels):
        vals = [get[(n, v)][k] for n in xs for v in ("plain", "token_conditioned") if (n, v) in get]
        vals += [get[(n, "plain")][kc] for n in xs if (n, "plain") in get]
        lo = max(min(vals), ylim[0])
        ax = sp.Axes(d, 90, 100 + i * 315, 1150, 230, (-0.5, len(xs) - 0.5), (min(lo, 0) - 0.02, 1.02))
        ax.frame("representation stage", "", t, xticks=list(range(len(xs))), xticklabels=labels)
        for b in ex.eagle_blocks():
            X = ax.px(b)
            d.add(f"<line x1='{X}' y1='{ax.y0}' x2='{X}' y2='{ax.y0 + ax.h}' stroke='#9c9c9c' stroke-dasharray='4 3'/>")
        series = [("plain", k, sp.SERIES[0], None, "linear: H(t) -> H(t+1)"),
                  ("token_conditioned", k, sp.SERIES[1], None, "linear: [H(t); emb(x_t+1)] -> H(t+1)"),
                  ("plain", kc, "#9c9c9c", "5 3", "copy baseline: H(t+1) = H(t)")]
        for v, key, col, dash, name in series:
            ys = [get[(n, v)][key] if (n, v) in get else float("nan") for n in xs]
            ys = [max(y, ax.ya) if not math.isnan(y) else y for y in ys]
            pts = [(j, y) for j, y in enumerate(ys) if not math.isnan(y)]
            ax.line([p[0] for p in pts], [p[1] for p in pts], col, dash=dash,
                    labels=[labels[p[0]] for p in pts], name=name)
        if i == 0:
            sp.legend(d, 1255, 120, [(s[4], s[2], s[3]) for s in series], size=10)
    d.text(24, 1040, "Values below the axis floor are clipped to it (see CSV for exact numbers).", 10, sp.INK2)
    d.save(f"{out}/plots/11_next_feature_prediction.svg")


def multi_geometry(ex, te, out, n_tokens, seed):
    """Geometry / PCA / CKA on a pool of test-set token positions (all after the system prompt)."""
    stages = ["emb"] + [block_name(b) for b in range(1, ex.n_layers + 1)] + ["final_norm"] + REG_STAGES_EXTRA
    stages = [s for s in stages if s in te or s == "concat"]
    eb = ex.eagle_blocks()
    lens = [x.shape[0] for x in te["emb"]]
    allpos = [(i, t) for i, L in enumerate(lens) for t in range(L)]
    g = random.Random(seed)
    pick = sorted(g.sample(allpos, min(n_tokens, len(allpos))))
    M = {}
    for n in stages:
        S = get_stage(te, n, eb)
        M[n] = torch.stack([S[i][t].float() for i, t in pick])
    geom = {n: geometry(M[n]) for n in stages}
    keys = list(geom["emb"].keys())
    with open(f"{out}/csv/geometry_multi_prompt.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stage"] + keys)
        for n in stages:
            w.writerow([n] + [f"{geom[n][k]:.6g}" for k in keys])
    # massive-activation census: share of pooled positions whose norm exceeds 10x the stage median norm
    with open(f"{out}/csv/massive_activation_census.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stage", "n_positions", "frac_norm_gt_10x_median", "max_norm_over_median"])
        for n in stages:
            nr = M[n].norm(dim=1)
            med = nr.median()
            w.writerow([n, len(nr), f"{(nr > 10 * med).float().mean().item():.5f}", f"{(nr.max() / med).item():.4g}"])
    cka_n = min(3000, len(pick))
    grams = {}
    for n in stages:                                   # centred, Frobenius-normalised Gram per stage
        X = M[n][:cka_n].cuda().double()
        X = X - X.mean(0)
        K = X @ X.T
        grams[n] = K / K.norm()
    C = [[float((grams[a] * grams[b]).sum()) for b in stages] for a in stages]   # linear CKA (Kornblith et al. 2019)
    del grams
    with open(f"{out}/csv/cka_matrix_multi_prompt.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stage"] + stages)
        for a, row in zip(stages, C):
            w.writerow([a] + [f"{x:.5f}" for x in row])
    lab = {n: n.replace("final_norm", "norm") for n in stages}
    d = sp.Doc(1000, 1000)
    sp.heatmap(d, 110, 70, 26, 26, C, [lab[s] for s in stages], [lab[s] for s in stages],
               f"Plot 10 - Linear CKA between stages ({cka_n} test token positions, multi-prompt)", 0, 1, label_size=9)
    d.text(110, 990, "CKA = 1: same representational geometry up to rotation / isotropic scaling. Dark = similar.", 11, sp.INK2)
    d.save(f"{out}/plots/10_cka_stages_multi_prompt.svg")
    return geom, C, stages


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(ROOT, "config/config.yaml"))
    ap.add_argument("--fusion_ckpt", default=os.path.join(ROOT, "checkpoints/qwen3_1.7b_18k/epoch_4.pt"))
    ap.add_argument("--out", default=os.path.join(ROOT, "experiments/pca_geometry/outputs"))
    ap.add_argument("--n_train", type=int, default=400)
    ap.add_argument("--n_val", type=int, default=80)
    ap.add_argument("--n_test", type=int, default=150)
    ap.add_argument("--max_tokens", type=int, default=512)
    ap.add_argument("--geom_tokens", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip_regression", action="store_true")
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(args.seed)
    out = args.out
    for sub in ("plots", "plots/blocks", "csv"):
        os.makedirs(f"{out}/{sub}", exist_ok=True)
    logf = open(f"{out}/run.log", "a")

    def log(s):
        line = f"[{time.strftime('%H:%M:%S')}] {s}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    cfg = yaml.safe_load(open(args.config))
    log(f"config {args.config}; target {cfg['target_model']['name']}; feature_layer_ids "
        f"{cfg['target_model']['feature_layer_ids']}; fusion ckpt {args.fusion_ckpt}")
    target = TargetLLM(cfg["target_model"])          # loaded once, reused for every pass
    tok = target.tokenizer
    device = target.lm_head.weight.device
    ex = StageExtractor(target, args.fusion_ckpt)
    mc = target.model.config
    log(f"layers {mc.num_hidden_layers}, hidden {mc.hidden_size}, heads {mc.num_attention_heads}/{mc.num_key_value_heads}"
        f" kv, head_dim {getattr(mc, 'head_dim', None)}, intermediate {mc.intermediate_size}, vocab {mc.vocab_size}")

    names, H, res, toks = single_prompt(ex, tok, device, out, log)
    log(f"single-prompt part done: {len(toks)} tokens, {len(names)} stages")

    # multi-prompt data: train/val from draft-training conversations (split by ShareGPT root id), test = the draft's
    # held-out test conversations (never seen by the draft's fc either)
    sp_ = probe_splits(os.path.join(ROOT, cfg["data"]["path"]), cfg["data"]["test_fraction"], cfg["train"]["seed"],
                       0.02, args.seed)
    stages = ["emb"] + [block_name(b) for b in range(1, ex.n_layers + 1)] + ["final_norm"] + \
             (["g"] if ex.fusion is not None else [])
    split_data = {}
    for split, n in (("train", args.n_train), ("val", args.n_val), ("test", args.n_test)):
        convs = load_conversations(cfg, tok, sp_[split], n, args.seed, args.max_tokens)
        split_data[split] = collect(ex, convs, device, stages)
        ntok = sum(x.shape[0] for x in split_data[split]["emb"])
        log(f"{split}: {len(convs)} conversations, {ntok} positions after the system prompt")
        with open(f"{out}/csv/conversation_ids_{split}.txt", "w") as f:
            f.write("\n".join(c["id"] for c in convs))

    geom_m, C, cstages = multi_geometry(ex, split_data["test"], out, args.geom_tokens, args.seed)
    ev_progression(ex, names, res, out, multi=geom_m)
    log("multi-prompt geometry + CKA done")

    if not args.skip_regression:
        alphas = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]
        rows = next_feature(ex, split_data["train"], split_data["val"], split_data["test"], device, out, log, alphas)
        plot_next_feature(ex, rows, out)
    log("done")


if __name__ == "__main__":
    main()
