#!/bin/bash
# 2026-11-26: trains the sum and attn pooling models on the GPU while v2_chain4.sh's variants bench (CPU, combos section) is still running. chain4 skips model files that exist.
cd "$(dirname "$0")/.."
PY=../sts_cockpit_venv/bin/python; LOG=data/pipeline/logs
for p in sum attn; do
  [ -f model_objects/runs/set_V6_fliphard_pool${p}_s0_1126.pt ] || $PY -I -u scripts/train_set.py --save-as runs/set_V6_fliphard_pool${p}_s0_1126 --device mps --pool $p > $LOG/v2_train_pool$p.log 2>&1
  echo "V2POOL $p $(grep 'finetune (all floors)' $LOG/v2_train_pool$p.log | cut -c1-110) $(date '+%m-%d %H:%M')"
done
