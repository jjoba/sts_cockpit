#!/bin/bash
# 2026-11-26: the confirmed default (d128, 4 layers, attention pooling), two seeds, on the 2026-11-14 snapshots; bench against the mean-pooled d128 L4 model (set_V6_fliphard_widedeep_s0_1126) and production, on the GPU.
cd "$(dirname "$0")/.."
PY=../sts_cockpit_venv/bin/python; LOG=data/pipeline/logs; V=runs/set_V6_fliphard
stamp() { echo "V2CHAIN6 $* $(date '+%m-%d %H:%M')"; }
for s in 0 1; do
  [ -f model_objects/${V}_d128L4attn_s${s}_1126.pt ] || $PY -I -u scripts/train_set.py --save-as ${V}_d128L4attn_s${s}_1126 --device mps --d 128 --layers 4 --pool attn --seed $s > $LOG/v2_train_d128L4attn_s$s.log 2>&1 || { stamp "TRAIN seed $s FAILED"; exit 1; }
  stamp "trained seed $s: $(grep 'finetune (all floors)' $LOG/v2_train_d128L4attn_s$s.log | cut -c1-110)"
done
$PY -I scripts/interaction_bench.py --device mps --models production/current,${V}_widedeep_s0_1126,${V}_d128L4attn_s0_1126,${V}_d128L4attn_s1_1126 --name v2_set_default --sections lift,picks,multipicks,upgrades,copies,combos --reference set_V6_fliphard_widedeep_s0_1126 > $LOG/v2_bench_default.log 2>&1 || stamp "BENCH FAILED"
stamp DONE
