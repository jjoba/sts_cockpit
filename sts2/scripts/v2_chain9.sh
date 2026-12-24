#!/bin/bash
# 2026-11-27: V8 = V7 + card enchantments (compare_v1_v5.ench_block, sidecar data/snapshots/enchant.csv.gz from extract_enchant.py). Same recipe, data and seed as the production V7 survival
# set transformer (set_V7_d128L4attn_surv_s0_1127, every-state val 0.5306), so the val log loss is a matched comparison. Then the held-out lift bench against production and V7. Nothing is promoted.
cd "$(dirname "$0")/.."
PY=../sts_cockpit_venv/bin/python; LOG=data/pipeline/logs; R=runs
stamp() { echo "V2CHAIN9 $* $(date '+%m-%d %H:%M')"; }
n=set_V8_d128L4attn_surv_s0_1127
if [ ! -f model_objects/$R/$n.pt ]; then
  $PY -I -u scripts/train_set.py --save-as $R/$n --device mps --d 128 --layers 4 --pool attn --head survival --features V8 > $LOG/v2_train_$n.log 2>&1 || { stamp "TRAIN FAILED"; exit 1; }
fi
stamp "trained $n: $(grep 'finetune (all floors)' $LOG/v2_train_$n.log | cut -c1-120)"
$PY -I scripts/interaction_bench.py --device mps --models production/current,$R/set_V7_d128L4attn_surv_s0_1127,$R/$n --name v2_v8_enchant --sections lift --reference set_V7_d128L4attn_surv_s0_1127 > $LOG/v2_bench_v8.log 2>&1 || stamp "BENCH FAILED"
stamp DONE
