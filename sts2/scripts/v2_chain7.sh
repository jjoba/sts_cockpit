#!/bin/bash
# 2026-11-26: the two default-architecture models (d128, 4 layers, attention pooling) on the 2026-11-14 snapshots, one with classifier heads and one with survival heads (per-floor hazards,
# milestones derived), seed 0, then a GPU bench of both against production and the mean-pooled d128 L4 classifier (reference: the attention classifier). Replaces v2_chain6.sh.
cd "$(dirname "$0")/.."
PY=../sts_cockpit_venv/bin/python; LOG=data/pipeline/logs; V=runs/set_V6_fliphard
stamp() { echo "V2CHAIN7 $* $(date '+%m-%d %H:%M')"; }
for h in clf surv; do
  head=classifier; [ $h = surv ] && head=survival
  [ -f model_objects/${V}_d128L4attn_${h}_s0_1126.pt ] || $PY -I -u scripts/train_set.py --save-as ${V}_d128L4attn_${h}_s0_1126 --device mps --d 128 --layers 4 --pool attn --head $head --seed 0 > $LOG/v2_train_d128L4attn_$h.log 2>&1 || { stamp "TRAIN $h FAILED"; exit 1; }
  stamp "trained $h: $(grep 'finetune (all floors)' $LOG/v2_train_d128L4attn_$h.log | cut -c1-120)"
done
$PY -I scripts/interaction_bench.py --device mps --models production/current,${V}_widedeep_s0_1126,${V}_d128L4attn_clf_s0_1126,${V}_d128L4attn_surv_s0_1126 --name v2_set_clf_vs_surv --sections lift,picks,multipicks,upgrades,copies,combos --reference set_V6_fliphard_d128L4attn_clf_s0_1126 > $LOG/v2_bench_clf_surv.log 2>&1 || stamp "BENCH FAILED"
stamp DONE
