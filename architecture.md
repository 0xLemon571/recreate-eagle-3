# EAGLE-3 — Architecture

Target model: Vicuna-13B.

## Folder structure

```
Eagle3/
├── .venv/
├── config/
├── scripts/
│   └── run_generation.py
├── src/
│   ├── data/
│   ├── evaluation.py/
│   │   └── evaluate_benchmark.py
│   ├── models/
│   │   ├── draft_model.py
│   │   ├── feature_fusion.py
│   │   └── target_model.py
│   └── training/
│       ├── loss.py
│       └── train.py
├── tests/
└── architecture.md
```

## Workflow

### Training

1. The prefix goes into the target Large Language Model (LLM), which predicts the next token.
2. Hidden states from multiple decoder layers of the target (low, middle, high) are concatenated and passed through an FC (fully connected) layer, which projects them to a single feature dimension (`g`).
3. `g` goes to the draft model, which concatenates it with the embedding of the shifted token: the fused feature of token `t` is paired with the embedding of token `t+1`, the token sampled after it. This gives the draft model the sampling result, which `g` alone does not contain. In later draft steps, the draft model's own output `a` replaces `g`, and the shifted token is the token the draft model sampled. In training, at the first draft step the shifted token is taken from the training data.
4. The concatenated vector passes through an FC layer back to a single feature dimension, then through a decoder layer to produce a hidden state.
5. The hidden state goes through the target model's original LM head to produce the token.
6. For the next token prediction, the draft model is given its own predicted hidden feature, not the ground-truth feature (train-time testing).

### Inference

1. Build a tree of draft tokens: each node expands to its top-k probability tokens, down to a fixed depth.
2. Pass the tree to the target LLM with a tree attention mask (4D mask, tree depths as position ids), using the target's KV (key-value) cache for the accepted prefix.
3. Apply the acceptance algorithm.
4. Accepted tokens are appended to the prefix; rejected tokens are discarded.

## src/data/

- Data loading and preprocessing.

## src/models/

### target_model.py
- Loads the target LLM (Vicuna-13B).
- Runs the prefix and predicts the next token.
- Returns the hidden states from multiple decoder layers (low, middle, high), consumed by `feature_fusion.py`.
- Provides the original LM head and the embedding layer, both reused by `draft_model.py`.
- Inference: accepts a KV cache (`past_key_values`) and a 4D tree attention mask with tree-depth `position_ids`; the tree nodes are appended to the cache and the caller crops them off.

### feature_fusion.py
- Concatenates the hidden states from multiple decoder layers of the target.
- Passes them through an FC layer, which projects them to a single feature dimension (`g`).
- `g` is consumed by `draft_model.py`.

### draft_model.py
- Contains the draft model.
- Concatenates `g` with the embedding of the shifted token.
  - Shifted token: the fused feature of token `t` (`g_t`) is paired with the embedding of token `t+1`, the token sampled after it. The draft predicts token `t+2`.
  - Training, first draft step: token `t+1` is taken from the training data, not from the draft model's output.
  - Later draft steps: the draft model's own output `a` replaces `g`, and the shifted token is the token the draft model sampled.
  - The embedding layer is shared with the target model (`TargetLLM.embed_tokens`).
- Passes the concatenated vector through an FC layer back to a single feature dimension, then through a decoder layer to produce a hidden state.
  - Sequence input: the concatenation is done for every position, `[g_i or a_i ; emb(token i+1)]` (`g_i` at the first draft step, the draft's own `a_i` at later steps). The full sequence of these vectors goes through the FC layer and the decoder layer.
  - The decoder layer uses causal attention over this sequence to produce the next `a`.
- The hidden state goes through the target model's original LM head to produce the token.
- Inference: accepts a KV cache (`past_key_values`, one decoder layer) and a 4D tree attention mask with tree-depth `position_ids`. The caller owns the cache and crops it back to the accepted length to discard rejected tree nodes.

## src/training/

### loss.py
- Calculates the training loss:
  - Token loss (the final loss).

### train.py
- Performs the training updates of the draft model using the loss from `loss.py`.
- Uses train-time testing: for the next token prediction, the draft model is given its own predicted hidden feature, not the ground-truth feature.

## src/evaluation.py/

### evaluate_benchmark.py
- Evaluates the model on benchmarks.

## scripts/

### run_generation.py
- Runs text generation (inference):
  1. Builds a tree of draft tokens: each node expands to its top-k probability tokens, down to a fixed depth.
  2. Passes the tree to the target LLM with a tree attention mask.
  3. Applies the acceptance algorithm.
  4. Appends accepted tokens to the prefix; rejected tokens are discarded.

## config/

- Configuration files.

## tests/

- Tests for the project.