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
3. `g` goes to the draft model, which concatenates it with the embedding of the shifted token.
4. The concatenated vector passes through an FC layer back to a single feature dimension, then through a decoder layer to produce a hidden state.
5. The hidden state goes through the target model's original LM head to produce the token.
6. For the next token prediction, the draft model is given its own predicted hidden feature, not the ground-truth feature (train-time testing).

### Inference

1. Build a tree of draft tokens: each node expands to its top-k probability tokens, down to a fixed depth.
2. Pass the tree to the target LLM with a tree attention mask.
3. Apply the acceptance algorithm.
4. Accepted tokens are appended to the prefix; rejected tokens are discarded.

## src/data/

- Data loading and preprocessing.

## src/models/

### target_model.py
- Loads the target LLM (Vicuna-7B).
- Runs the prefix and predicts the next token.
- Returns the hidden states from multiple decoder layers (low, middle, high), consumed by `feature_fusion.py`.
- Provides the original LM head, reused by `draft_model.py`.

### feature_fusion.py
- Concatenates the hidden states from multiple decoder layers of the target.
- Passes them through an FC layer, which projects them to a single feature dimension (`g`).
- `g` is consumed by `draft_model.py`.

### draft_model.py
- Contains the draft model.
- Concatenates `g` with the embedding of the shifted token.
- Passes the concatenated vector through an FC layer back to a single feature dimension, then through a decoder layer to produce a hidden state.
- The hidden state goes through the target model's original LM head to produce the token.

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