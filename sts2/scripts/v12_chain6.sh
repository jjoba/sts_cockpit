#!/bin/bash
# 2026-12-13 (user: implement the diminishing-returns copy prior of item 21 and train a pilot seed): 12.6.1.0 = the 12.0.1 recipe (refreshed data, d128 x 4 layers, 10 epochs, seed 0) plus controls.CopyPenalty
# (weight 1, K 8 extra copies, margin 0, decay 1, plain and upgraded, only for steps beyond 1,000 training rows per count, every 2nd step). Then registry fit and test eval. Nothing is promoted.
cd "$(dirname "$0")/.."
PY=../sts_cockpit_venv/bin/python; LOG=data/pipeline/logs; R=runs
stamp() { echo "V12CHAIN6 $* $(date '+%m-%d %H:%M')" | tee -a $LOG/v12_refresh.log; }
caffeinate -i -w $$ &
N=set_V12_d128L4attn_surv_ep10_dup1_s0_1213; tries=0
while [ ! -f model_objects/$R/$N.pt ]; do
  tries=$((tries + 1)); [ $tries -gt 24 ] && { stamp "GAVE UP $N"; exit 1; }
  $PY -I -u scripts/train_v12.py --save-as $R/$N --device mps --seed 0 --resume --stop-epoch 2 --dup-weight 1 --dup-k 8 --dup-every 2 >> $LOG/v12_train_$N.log 2>&1
  stamp "$N attempt $tries exit $?"
done
stamp "trained $N: $(grep 'best epoch' $LOG/v12_train_$N.log | tail -1 | cut -c1-140)"
$PY -I -u scripts/registry.py fit 12.6.1 > $LOG/registry_fit_12.6.1.log 2>&1; stamp "registry fit 12.6.1 exit $?"
$PY -I -u scripts/eval_v12.py --members $R/$N --name v12_12.6.1 --device mps > $LOG/v12_eval_12.6.1.log 2>&1; stamp "eval 12.6.1 exit $?"
$PY -I -u ../analyses/sts2_v12_duplicate_effects.py data/bench/v12_dup_12.6.1.csv $R/$N 200 > $LOG/dup_12.6.1.log 2>&1; stamp "duplicate effects exit $?"
stamp DONE
