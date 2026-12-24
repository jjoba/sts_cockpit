#!/bin/bash
# 2026-11-26: pooling test on the d64 x 2 layer set transformer (mean is the baseline): sum pooling and attention pooling (4 learned queries). Runs after v2_chain2.sh so it sees the same
# data as that chain's final d64 model (new data if the catch-up worked, else the 2026-11-14 snapshots). Bench: lift and the combos section, which is where pooling should show.
cd "$(dirname "$0")/.."
PY=../sts_cockpit_venv/bin/python; LOG=data/pipeline/logs
stamp() { echo "V2CHAIN3 $* $(date '+%m-%d %H:%M')"; }
while pgrep -f v2_chain2.sh > /dev/null; do sleep 60; done
if [ -f model_objects/runs/set_V6_fliphard_s0_new.pt ]; then base=runs/set_V6_fliphard_s0_new; sfx=new; else base=runs/set_V6_fliphard_s0_1126; sfx=1126; fi
stamp "baseline $base"
models=production/current,$base
for p in sum attn; do
  $PY -I -u scripts/train_set.py --save-as runs/set_V6_fliphard_pool${p}_s0_$sfx --device mps --pool $p > $LOG/v2_train_pool$p.log 2>&1 && { models=$models,runs/set_V6_fliphard_pool${p}_s0_$sfx; stamp "pool $p: $(grep 'finetune (all floors)' $LOG/v2_train_pool$p.log | cut -c1-120)"; } || stamp "TRAIN pool $p FAILED"
done
$PY -I scripts/interaction_bench.py --models $models --name v2_set_pooling --sections lift,picks,multipicks,upgrades,copies --reference $(basename $base) > $LOG/v2_bench_pool.log 2>&1 || stamp "BENCH FAILED"
stamp DONE
