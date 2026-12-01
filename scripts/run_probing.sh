#!/usr/bin/env bash
# Layer-wise linear probing on GPU0: learning-rate pilot, full training of every probe, test evaluation.
# Run from the project root:  bash scripts/run_probing.sh [pilot|train|eval|all]   (default: all)
# Every stage resumes: probes whose results/probing/<tag>/train_<key>.json exists are skipped.
set -euo pipefail
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTHONPATH=.
PY=.venv/bin/python
PILOT_KEYS="6 22"
PILOT_LRS="3e-4 1e-3 3e-3"
PILOT_STEPS=400
stage=${1:-all}
mkdir -p logs

if [[ $stage == pilot || $stage == all ]]; then
  for lr in $PILOT_LRS; do
    $PY -m src.probing.train_probes --keys $PILOT_KEYS --lr "$lr" --max-steps $PILOT_STEPS --tag "pilot_lr$lr" \
      2>&1 | tee -a logs/probing_pilot.log
  done
fi

# learning rate with the lowest mean validation cross-entropy over the pilot layers
pick_lr() {
  $PY - "$PILOT_LRS" "$PILOT_KEYS" <<'EOF'
import json, sys
lrs, keys = sys.argv[1].split(), sys.argv[2].split()
score = {lr: sum(json.load(open(f"results/probing/pilot_lr{lr}/train_{k}.json"))["best_val_ce"] for k in keys) / len(keys)
         for lr in lrs}
print(min(score, key=score.get))
EOF
}

if [[ $stage == train || $stage == all ]]; then
  LR=$(pick_lr)
  echo "lr from the pilot: $LR" | tee -a logs/probing_train.log
  $PY -m src.probing.train_probes --lr "$LR" --tag main 2>&1 | tee -a logs/probing_train.log
fi

if [[ $stage == eval || $stage == all ]]; then
  $PY -m src.probing.evaluate_probes --tag main 2>&1 | tee -a logs/probing_eval.log
fi
