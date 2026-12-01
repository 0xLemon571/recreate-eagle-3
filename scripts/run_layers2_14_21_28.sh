#!/usr/bin/env bash
# Train the EAGLE-3 draft with fused layers 2, 14, 21 and raw 28 and evaluate epoch_4 on MT-bench / HumanEval / GSM8K, all on GPU0
cd /home/psquare_a4000_power/prakhar/Eagle3
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTHONPATH=.
CFG=config/retrain_18k_layers2_14_21_28.yaml
H=logs/handoff_layers2_14_21_28raw.log
echo "$(date) training started on GPU0 ($CFG)" >> $H
.venv/bin/python -m src.training.train --config $CFG > logs/train_18k_layers2_14_21_28raw.log 2>&1
rc=$?; echo "$(date) training finished (exit $rc)" >> $H
[ $rc -eq 0 ] || exit $rc
.venv/bin/python -m src.evaluation.evaluate_benchmark --config $CFG \
  --checkpoint checkpoints/qwen3_1.7b_18k_layers2_14_21_28raw/epoch_4.pt \
  --output results/qwen3_1.7b_18k_layers2_14_21_28raw_epoch4_gpu0.json > logs/eval_18k_layers2_14_21_28raw_gpu0.log 2>&1
echo "$(date) evaluation finished (exit $?)" >> $H
