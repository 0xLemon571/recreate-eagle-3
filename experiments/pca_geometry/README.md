# Layer-wise PCA and feature geometry of the EAGLE-3 target (Qwen3-1.7B)

Separate experiment: it does not modify `src/`, `config/` or checkpoints. It imports `TargetLLM`, `FeatureFusion`, `RMSNorm`, `encode`, `to_messages` and `probe_splits` read-only. Run on GPU0 (RTX 4000 Ada) on 2026-11-27.

```
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 python experiments/pca_geometry/run_pca_geometry.py   # ~8 min
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 python experiments/pca_geometry/fusion_analysis.py    # ~5 min
```

Claim labels: **[a]** established result with citation, **[b]** first-principles reasoning or a direct measurement in this experiment, **[c]** speculation.

## 1. Implementation facts (from the code, verified at run time)

| Item | Value / location |
|---|---|
| Target | `Qwen/Qwen3-1.7B`, bf16, frozen (`config/config.yaml`, `src/models/target_model.py`) |
| Decoder blocks | 28 `Qwen3DecoderLayer` blocks. Each block: `x + Attn(RMSNorm(x))`, then `+ MLP(RMSNorm(·))`. Attention has 16 query heads and 8 KV heads, head_dim 128, q_norm/k_norm and RoPE. MLP is SwiGLU 2048→6144→2048 |
| Embedding | `model.model.embed_tokens`, 151936 × 2048. There is **no additive positional embedding** (RoPE rotates q/k inside attention), so the input to block 1 equals the embedding exactly |
| Final norm | `model.model.norm` (RMSNorm) → `lm_head`. HF `hidden_states[28]` is post-norm, so the raw block-28 output is only available through a hook |
| EAGLE-3 features | `feature_layer_ids: [1, 13, 24]` (0-based) = outputs of **blocks 2, 14, 25** = `hidden_states[2, 14, 25]` |
| Fusion | `torch.cat(feats, -1)` (6144) → `FeatureFusion.fc` 6144→2048 = `g` → draft `midlayer.hidden_norm(g)`, concatenated with `input_layernorm(emb(x_{t+1}))`. `fc` / `hidden_norm` weights come from `checkpoints/qwen3_1.7b_18k/epoch_4.pt` (your baseline draft) |

**Extraction.** One forward pass through the project's own `TargetLLM.forward`, with read-only hooks on: `embed_tokens` output, a pre-hook on block 1's input, block 1's `input_layernorm`, every block's output, and `model.norm`. The hooks are removed after the pass. `csv/verification_checks.csv` has **37/37 checks equal bit-for-bit**:
- hook outputs vs HF `hidden_states` for blocks 1–27;
- final_norm vs `hidden_states[28]`;
- block 1 recomputed by hand from its input (including residuals);
- the three EAGLE-3 features vs the block hooks;
- `lm_head(final_norm)` vs the model logits;
- input to block 1 vs the embedding.

## 2. Methodology

- **Single prompt** (the capitals sentence): 36 tokens. The plain tokenizer adds no special tokens, so position 0 is "The" (`csv/token_table.csv`). There are 35 stages: `emb`, `in_B1`, `in_B1_ln`, `B1..B28`, `final_norm`, `concat`, `g`, `g_hnorm`.
- **PCA.** One independent PCA per stage: centred, float64 SVD, tokens as observations. With n = 36 the rank is at most 35, so explained-variance ratios are relative to that subspace. PC signs are flipped to correlate with the previous stage; this is cosmetic.
- **Position-0 variants.** Every PCA is run twice, on all positions and with position 0 excluded, because position 0 carries a massive activation (§3).
- **Multi-prompt data.** Regenerated ShareGPT conversations in the training chat template, truncated to 512 tokens. Only positions after the shared system prompt are used: the system prompt is identical in every conversation, so including it would leak between splits.
  - Train: 400 conversations, 138,897 pairs.
  - Validation: 80 conversations, 27,677 positions.
  - Test: 150 conversations, 52,644 pairs.
  - Train/validation are split by ShareGPT root id. Test is the draft's held-out test split (`probe_splits`), so the `fc` producing `g` never saw it. Ids are in `csv/conversation_ids_*.txt`.
  - Multi-prompt geometry and CKA use 4000 / 3000 sampled test positions.
- **Next-feature regression.** Ridge regression H(t) → H(t+1) within each conversation, with an intercept.
  - λ = α · mean eigenvalue of the training covariance, α chosen on validation from 1e-5 to 100.
  - Metrics on test: MSE; R² = 1 − SSE / SSE(train-mean predictor), pooled over dimensions; raw cosine; centred cosine (prediction and target minus the train mean).
  - Baselines: copy H(t+1) = H(t), and the train mean.
  - Extra variant: **token-conditioned** [H(t); emb(x_{t+1})] → H(t+1). This is EAGLE's input. It is not run for `emb`, where it would be trivially exact.
- **Fusion analysis** (`fusion_analysis.py`, same test conversations; 200 train conversations for its ridge fits): each fused layer's share of the variance of `concat` and of `g = Σ_b W_b x_b`, and same-position ridge recoverability between layers.

## 3. Results

### Massive activation at position 0 (dominates the all-token PCA)

From block 3 through block 27, position 0 has a single coordinate of about 11,900 in dimension 1793. Its norm is about 14,000, against a median of 28 to 2,900 for the other tokens (500× at block 3, 5× at block 27). Block 28 removes it (ratio 0.98). With position 0 included, PC1 explains 99.99% (block 3) down to 75% (block 27): it is simply the "position 0 vs. rest" axis.

This is the documented massive-activation / attention-sink phenomenon [a] ([Sun et al., COLM 2024, arXiv:2402.17762](https://arxiv.org/abs/2402.17762); attention sinks: Xiao et al., ICLR 2024, arXiv:2309.17453). The specific dimension (1793) and onset (block 3) are our measurement [b].

The multi-prompt pool (positions after the system prompt) has **no** token above 10× the median norm in any stage (`csv/massive_activation_census.csv`), so the regression is not driven by sinks. The interpretable single-prompt plots are the `excl0` panels.

### Key numbers (`csv/geometry_*.csv`, `csv/next_feature_prediction.csv`)

Column definitions:
- **PC1+PC2, PR**: multi-prompt PC1+PC2 explained variance and participation ratio (effective dimensionality).
- **mean cos**: mean pairwise cosine.
- **CKA prev**: linear CKA with the previous stage.
- **R² / +token**: next-feature R², plain / token-conditioned.
- **copy R²**: R² of the copy baseline.

| stage | mean norm | PC1+PC2 | PR | mean cos | CKA prev | R² | +token | copy R² |
|---|---|---|---|---|---|---|---|---|
| emb | 1.46 | 0.140 | 60 | 0.06 | – | 0.087 | – | −1.00 |
| B1 | 16.7 | 0.239 | 23 | 0.31 | **0.23** | 0.192 | 0.784 | −0.88 |
| B2 * | 23.7 | 0.206 | 30 | 0.36 | 0.98 | 0.233 | 0.723 | −0.79 |
| B8 | 62 | 0.079 | 137 | 0.42 | 0.94 | 0.291 | 0.541 | −0.33 |
| B14 * | 162 | 0.067 | 166 | 0.44 | 0.98 | 0.346 | 0.528 | −0.17 |
| B20 | 650 | 0.058 | 208 | 0.31 | 0.95 | 0.408 | 0.549 | −0.12 |
| B25 * | 1970 | 0.093 | 135 | 0.55 | 0.95 | 0.349 | 0.396 | −0.13 |
| B27 | 2970 | 0.132 | 70 | 0.72 | 0.89 | 0.350 | 0.383 | −0.12 |
| B28 | 2018 | 0.326 | **11** | 0.12 | **0.32** | 0.466 | 0.488 | 0.09 |
| final_norm | 127 | 0.268 | 21 | 0.15 | 0.52 | **0.489** | 0.576 | −0.03 |
| concat | 1977 | 0.093 | 136 | 0.54 | – | 0.359 | 0.406 | −0.13 |
| g | 402 | 0.039 | **255** | 0.04 | – | 0.410 | 0.460 | 0.12 |

\* = EAGLE-3 fusion block. All 35 stages are in the CSVs.

### Fusion (`csv/fusion_contributions.csv`, `csv/fusion_cross_layer_recoverability.csv`)

| fused block | share of concat variance | ‖W_b‖₂ in fc | share of g variance from W_b x_b |
|---|---|---|---|
| B2 | 0.02% | 4.42 | 0.35% |
| B14 | 0.85% | 4.23 | 3.8% |
| B25 | **99.1%** | 0.91 | **90.6%** |

Same-position ridge R² (rows predict columns): B25→B2 **0.54**, B25→B14 **0.51**, B28→B2 0.43, final_norm→B14 0.39. B25→final_norm 0.841 vs concat→final_norm 0.845.

## 4. Fusion analysis (Section 7 questions)

1. **Which layers?** Blocks 2, 14 and 25 (0-based ids 1, 13, 24), raw residual outputs before the final norm. The EAGLE-3 reference takes the *inputs* of layers 2, L/2 and L−3 (comment in `config.yaml`).
2. **Why concatenate?**
   - [a] EAGLE-3 removed EAGLE's feature-prediction loss, because it limited gains from more data. It then fused low-, mid- and high-level features, so the draft is no longer tied to reproducing only top-layer features ([Li et al., NeurIPS 2025, arXiv:2503.01840](https://arxiv.org/abs/2503.01840)).
   - [b] Concatenation followed by a learned linear map lets the training objective (token loss through TTT, i.e. training-time test) decide how to mix them.
3. **What each layer carries.**
   - [b, from this run and your earlier probes] Block 2 is still dominated by token identity. Its CKA with `emb` is 0.24, and adding emb(x_{t+1}) lifts its next-feature R² from 0.23 to 0.72. Its next-token probe CE is 3.96 (`results/probing/main/metrics.csv`).
   - Block 14 is organised by token type (entities vs function words, PC1 at block 14 in the single prompt), with probe CE 3.07.
   - Block 25 is organised by *what comes next*. In the single prompt, every " is" and " New" sits at one end of PC1 from block 25 onward. Probe CE is 1.02, and logit-lens CE is 1.52.
4. **Concat vs final layer.** Geometrically, concat **is** block 25: CKA(concat, B25) = 1.000, PCA explained variance and participation ratio are identical, and B25 is 99.1% of concat's variance because its norm is about 80× larger than B2's. Concat is not the final-layer representation: CKA(concat, final_norm) = 0.43, and it still carries the massive-activation dimension (removed only by block 28).
5. **Is complementary information preserved?** Yes, linearly. Block 25 recovers only 54% of B2's and 51% of B14's variance, so concat holds information B25 does not linearly encode [b]. That extra information hardly helps reconstruct final_norm (0.841 → 0.845); it concerns the input side (current token and local context), not the target's output.
   - Downstream usefulness has to come from accuracy, not geometry. In your own ablation (memory notes, GPU0, one training run each), [1,13,24] beat raw [25,26,27] on step-0 accuracy (0.577 vs 0.559) and τ (average accepted draft length; MT 2.59 vs 2.50, HumanEval 2.77 vs 2.61, GSM8K 3.05 vs 2.85).
   - The 4-layer and all-28-layer variants did not improve τ further.
   - That is evidence for complementarity, limited by single seeds.
6. **Different geometry?**
   - Raw concat: no (it is B25).
   - The trained `g`: yes. It is the most isotropic and highest-dimensional stage measured (mean pairwise cosine 0.04, participation ratio 255, vs 135 for B25). The fc spreads its input over many directions and up-weights B2 and B14 relative to B25 (spectral norms 4.4 / 4.2 vs 0.91).
   - Even so, about 91% of g's variance still comes from the B25 term, because of B25's raw scale. Whether the small-variance B2/B14 directions matter after `hidden_norm` and the nonlinear draft layer cannot be read off variance shares [c].

**Why fusion can help even if final-layer PCA looks "more structured".** A low-dimensional, cleanly clustered final layer (participation ratio 11–21) is good for the target's own next-token readout. But the draft must predict tokens 2..k steps ahead, and it runs on its own features after step 0. Information the top layer has compressed away (exact current-token identity, local syntax) is cheap to keep and is not linearly recoverable from B25. PCA explained variance measures where variance sits, not which directions a nonlinear draft head uses [b].

## 5. Research interpretation (Section 9)

1. **Evolution.**
   - Embeddings are near-isotropic (mean cosine 0.06) and grouped purely by token identity.
   - Block 1 transforms them strongly (CKA 0.23).
   - Blocks 2–27 make small incremental updates (consecutive CKA 0.89–0.98) while the residual norm grows about 125× (B2 → B27) and the space becomes anisotropic (mean cosine rising to 0.72).
   - Block 28 restructures the space (CKA 0.32 with B27), removes the position-0 sink, drops anisotropy (cosine 0.12) and collapses effective dimensionality.
   - Organisation moves from token identity (emb, B2) to token type (B14) to upcoming prediction (B25–final).
2. **Largest changes:**
   - Block 1 (CKA 0.23).
   - Block 3, the onset of the massive activation; this shows only when position 0 is included.
   - Block 28 (0.32), and the final RMSNorm (0.52 vs B28), which re-weights dimensions.
   - The mid-stack trend breaks near blocks 17 and 27 (consecutive CKA 0.92 / 0.89; also the steepest probe-CE drop is over blocks 16–22).
3. **More structured later?** Two separate things change:
   - **Linear dimensionality is not monotone.** Participation ratio goes 60 (emb) → 208 (B20) → 11 (B28) / 21 (final_norm). PC1+PC2 explained variance is U-shaped.
   - **Similarity (mean cosine) rises through the middle and falls at the end.**
   - "Structure" in the sense of grouping by function (all " is" together) is visible in late blocks, but it is a qualitative single-prompt observation [b].
4. **Lower-dimensional final layer?**
   - Yes relative to the middle and to the embeddings: participation ratio 11 (B28) / 21 (final_norm) vs 60 for emb and about 200 mid-stack, with 2 PCs explaining 27–33% vs 14% for emb.
   - But 90% of the variance still needs about 560–710 components. It is concentrated, not low-rank.
5. **Simpler relationships?** PCA shows concentration of variance, not simplicity of the map anyone must learn. It is not evidence of easier prediction by itself. That is why §8 was measured separately.
6. **Final vs embeddings.**
   - Norm about 90× larger; 2-PC variance about 2× higher.
   - CKA 0.12 between emb and final_norm, and 0.04 between emb and B28 (`cka_matrix_multi_prompt.csv`), i.e. almost unrelated geometry.
   - Organised by next-token role rather than current-token identity: repeated tokens such as " is" no longer coincide.
7. **Why multiple layers.** See §4 points 2, 5 and 6: complementary input-side information that is not linearly recoverable from the top layer, plus the empirical τ gain in your ablation.
8. **Useful complementary information?** Linearly complementary: yes (R² 0.51–0.54). Useful for drafting: modestly supported by one ablation (±0.1–0.2 τ), not by this geometric analysis.
9. **Next-feature predictability.**
   - Plain linear R² rises from 0.09 (emb) to 0.41 (B16–B19), dips to 0.35 at B23–B27, and is highest at **B28 (0.47) and final_norm (0.49)**.
   - The copy baseline is worse than the mean almost everywhere (R² < 0), so consecutive features are not just similar to each other.
   - Raw cosine is not comparable across stages: the mean predictor alone scores 0.74–0.85 at B25–B27 because of anisotropy. Centred cosine follows the same ordering as R².
   - Token conditioning helps most where the feature is still mostly the token itself: +0.59 at B1, +0.37 at B4, +0.18 at B14, +0.05 at B25, +0.09 at final_norm. With linear maps, knowing x_{t+1} does not resolve much of the uncertainty in late features.
10. **What this says about EAGLE/EAGLE-3.**
    - EAGLE-1's premise, that feature-level autoregression on the top layer is more regular than token level [a] ([Li et al., ICML 2024](https://proceedings.mlr.press/v235/li24bt.html)), gets **weak, linear-only support**: final-layer features are the most linearly predictable stage, but R² of about 0.5 means half the variance is unpredictable from H(t).
    - The large gain from adding the next token appears in early layers, not at the top. This does not reproduce EAGLE's "advanced token resolves the uncertainty" result under a linear model. EAGLE's evidence is end-to-end speedup with a nonlinear attention draft over the whole prefix, which this experiment cannot test [b].
    - EAGLE-3 itself does not regress features at all; it is trained only on token loss (consistent with your `ttt_loss`). These measurements are context for its design, **not** a test or proof of it.

## 6. Limitations

- **Consecutive positions are not the drafting process.** The draft predicts tokens from a growing prefix with attention and its own previous outputs (TTT). A position-wise linear map with a one-token context sees far less, so all R² values are lower bounds on what a nonlinear, context-using model could achieve. Transitions also depend strongly on content (code vs prose; user vs assistant turns are pooled here).
- **Pooled R² and MSE weight high-variance dimensions.** Raw MSE grows with the residual norm (about 1e-3 at emb, about 1e3 at B28) and is not comparable across stages; use R² or centred cosine.
- **Ridge regularisation.** λ is selected on validation; train/test are disjoint conversations (and root ids). With 139k pairs for 2048–8192 inputs, α settled at 1e-5 to 1 and the fits are stable.
- **The single prompt has 36 points.** PCA is limited to rank 35, and repeated tokens (5× " capital", 5× ".") make early-layer plots look very clustered by construction. Single-prompt numbers are illustrations; the multi-prompt CSVs are the quantitative results.
- **Sample sizes and seeds.**
  - CKA uses 3000 test positions; linear CKA is invariant only to orthogonal transforms and isotropic scaling.
  - One checkpoint is used for `fc` (18K epoch_4); `g` geometry may differ for the other drafts.
  - The ablation evidence cited in §4 is one seed per configuration.
- **Trajectory plot (Plot 8).** It uses one common PCA basis over stages emb..B28, each scaled by its mean token norm, without per-stage centring, and excluding position 0. Coordinates are comparable across stages only within that documented basis. The per-panel PCAs in Plots 3–4 are **not** mutually comparable.

## 7. Files

```
experiments/pca_geometry/
  features.py              hook-based stage extractor + 37 verification checks
  run_pca_geometry.py      Parts A (single prompt) and B (multi-prompt geometry, CKA, next-feature ridge)
  fusion_analysis.py       EAGLE-3 fusion contributions + cross-layer recoverability
  svgplot.py               dependency-free SVG plotting (matplotlib is not installed)
  outputs/run.log
  outputs/csv/   token_table, verification_checks, pca_coordinates (stage x variant x position),
                 geometry_single_prompt, geometry_multi_prompt, massive_activation_census,
                 cka_matrix_multi_prompt, consecutive_stage_cosine_per_token, trajectory_common_pca,
                 next_feature_prediction, fusion_contributions, fusion_cross_layer_recoverability,
                 conversation_ids_{train,val,test}.txt
  outputs/plots/ 01 token embedding PCA          02 block-1 input vs embedding (+ input_layernorm)
                 blocks/block_01..28_pca.svg      04 dashboard, all 28 blocks (all / excl0)
                 05 final norm PCA                06 EAGLE-3 fusion: B2, B14, B25, concat, g, hidden_norm(g)
                 07 explained-variance progression (single prompt both variants + multi-prompt)
                 08 trajectories in a common basis + per-token cos(stage l-1, l) heatmap
                 09 geometry metrics per stage    10 CKA between all stages
                 11 next-feature prediction       12 cross-layer recoverability
```

All plots are SVG (vector, so any resolution); every point has a hover tooltip with its exact values. The figures were checked programmatically (well-formed, all marks inside the canvas) but could not be rendered and viewed on this machine.
