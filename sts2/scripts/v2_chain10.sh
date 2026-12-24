#!/bin/bash
# 2026-11-28: V9 = V8 + the kind and amount of the enchantment on each card (compare_v1_v5.ench_block2, sidecar data/snapshots/enchant2.csv.gz from extract_enchant.py; set_net n_ek: kind
# embedding and amount added to the card token). Same recipe, data and seed as production V8 (set_V8_d128L4attn_surv_s0_1127, every-state val 0.5290), so the val log loss is a matched comparison.
# Then the held-out lift bench against V8. Nothing is promoted.
cd "$(dirname "$0")/.."
PY=../sts_cockpit_venv/bin/python; LOG=data/pipeline/logs; R=runs
stamp() { echo "V2CHAIN10 $* $(date '+%m-%d %H:%M')"; }
n=set_V9_d128L4attn_surv_s0_1128
if [ ! -f model_objects/$R/$n.pt ]; then
  $PY -I -u scripts/train_set.py --save-as $R/$n --device mps --d 128 --layers 4 --pool attn --head survival --features V9 > $LOG/v2_train_$n.log 2>&1 || { stamp "TRAIN FAILED"; exit 1; }
fi
stamp "trained $n: $(grep 'finetune (all floors)' $LOG/v2_train_$n.log | cut -c1-120)"
$PY -I scripts/interaction_bench.py --device mps --models production/current,$R/$n --name v2_v9_kind_card --sections lift --reference set_V8_d128L4attn_surv_s0_1127 > $LOG/v2_bench_v9.log 2>&1 || stamp "BENCH FAILED"
stamp DONE
