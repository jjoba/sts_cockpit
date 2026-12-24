#!/bin/bash
# 2026-11-26: replaces v2_chain4.sh (its CPU combos bench would have needed ~7 more hours). After the pooling trainings (v2_pool_train.sh) finish: variants bench, then pooling bench, both with --device mps.
cd "$(dirname "$0")/.."
while pgrep -f "v2_pool_train.sh|train_set.py" > /dev/null; do sleep 30; done
PY=../sts_cockpit_venv/bin/python; LOG=data/pipeline/logs
stamp() { echo "V2CHAIN5 $* $(date '+%m-%d %H:%M')"; }
S=lift,picks,multipicks,upgrades,copies,combos
V=runs/set_V6_fliphard
stamp "pooling trained: sum $(grep 'finetune (all floors)' $LOG/v2_train_poolsum.log | cut -c1-110); attn $(grep 'finetune (all floors)' $LOG/v2_train_poolattn.log | cut -c1-110)"
$PY -I scripts/interaction_bench.py --device mps --models production/current,${V}_s0_1126,${V}_wide_s0_1126,${V}_deep_s0_1126,${V}_widedeep_s0_1126 --name v2_set_variants --sections $S --reference current > $LOG/v2_bench_variants.log 2>&1 || stamp "VARIANTS BENCH FAILED"
stamp "variants bench done"
m=production/current,${V}_s0_1126; for p in sum attn; do [ -f model_objects/${V}_pool${p}_s0_1126.pt ] && m=$m,${V}_pool${p}_s0_1126; done
$PY -I scripts/interaction_bench.py --device mps --models $m --name v2_set_pooling --sections $S --reference set_V6_fliphard_s0_1126 > $LOG/v2_bench_pool.log 2>&1 || stamp "POOLING BENCH FAILED"
stamp DONE
