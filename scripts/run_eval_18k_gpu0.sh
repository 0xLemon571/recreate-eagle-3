#!/usr/bin/env bash
# Re-evaluate the original 18K draft (layers [1, 13, 24], epoch_4) on GPU0 so its speedup / acceptance length are
# comparable with the GPU0 layer-26-28 run. Waits until that run (scripts/run_layers26_28.sh) has finished.
cd /home/psquare_a4000_power/prakhar/Eagle3
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTHONPATH=.
H=logs/handoff_eval_18k_gpu0.log
while pgrep -f "scripts/run_layers26_28.sh" > /dev/null; do sleep 60; done
echo "$(date) evaluating checkpoints/qwen3_1.7b_18k/epoch_4.pt on GPU0" >> $H
.venv/bin/python -m src.evaluation.evaluate_benchmark --config config/retrain_18k.yaml \
  --checkpoint checkpoints/qwen3_1.7b_18k/epoch_4.pt \
  --output results/qwen3_1.7b_18k_epoch4_gpu0.json > logs/eval_18k_gpu0.log 2>&1
echo "$(date) evaluation finished (exit $?)" >> $H
