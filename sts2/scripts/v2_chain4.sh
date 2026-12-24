#!/bin/bash
# 2026-11-26: replaces v2_chain2/3 after the user dropped the new-data retraining (partial download, 116k of ~420k runs, not enough to matter for architecture choices).
# Everything stays on the 2026-11-14 snapshots: finish deep (running), train wide+deep, bench the variants (with combos), then the pooling test (sum, attn) on d64 x 2 layers vs the mean baseline.
cd "$(dirname "$0")/.."
while pgrep -f train_set.py > /dev/null; do sleep 30; done   # deep, started by v2_chain2, finishes first
PY=../sts_cockpit_venv/bin/python; LOG=data/pipeline/logs
stamp() { echo "V2CHAIN4 $* $(date '+%m-%d %H:%M')"; }
train() { # save-as tag, log tag, extra args; skipped when the model file exists
  [ -f model_objects/runs/set_V6_fliphard_$1.pt ] && { stamp "have $1"; return 0; }
  $PY -I -u scripts/train_set.py --save-as runs/set_V6_fliphard_$1 --device mps ${@:3} > $LOG/v2_train_$2.log 2>&1 || { stamp "TRAIN $1 FAILED"; return 1; }
  stamp "trained $1: $(grep 'finetune (all floors)' $LOG/v2_train_$2.log | cut -c1-120)"
}
S=lift,picks,multipicks,upgrades,copies,combos
train widedeep_s0_1126 widedeep --d 128 --layers 4
models=production/current,runs/set_V6_fliphard_s0_1126; for t in wide deep widedeep; do [ -f model_objects/runs/set_V6_fliphard_${t}_s0_1126.pt ] && models=$models,runs/set_V6_fliphard_${t}_s0_1126; done
stamp bench $models
$PY -I scripts/interaction_bench.py --models $models --name v2_set_variants --sections $S --reference current > $LOG/v2_bench_variants.log 2>&1 || stamp "BENCH FAILED"
models=production/current,runs/set_V6_fliphard_s0_1126
for p in sum attn; do train pool${p}_s0_1126 pool$p --pool $p && models=$models,runs/set_V6_fliphard_pool${p}_s0_1126; done
stamp "bench $models"
$PY -I scripts/interaction_bench.py --models $models --name v2_set_pooling --sections $S --reference set_V6_fliphard_s0_1126 > $LOG/v2_bench_pool.log 2>&1 || stamp "BENCH FAILED"
stamp DONE
