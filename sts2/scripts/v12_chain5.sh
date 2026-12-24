#!/bin/bash
# 2026-12-12 (user: "queue two more seeds of 12.0.1"): seeds 1 and 2 of the 12.0.1 recipe (refreshed data, d128 x 4 layers, 10 epochs), then registry fit 12.0.1 (members + ensemble) and ensemble eval. Nothing is promoted.
cd "$(dirname "$0")/.."
PY=../sts_cockpit_venv/bin/python; LOG=data/pipeline/logs; R=runs
stamp() { echo "V12CHAIN5 $* $(date '+%m-%d %H:%M')" | tee -a $LOG/v12_refresh.log; }
caffeinate -i -w $$ &
for S in 1 2; do
  N=set_V12_d128L4attn_surv_ep10_s${S}_1211; tries=0
  while [ ! -f model_objects/$R/$N.pt ]; do
    tries=$((tries + 1)); [ $tries -gt 24 ] && { stamp "GAVE UP $N"; exit 1; }
    $PY -I -u scripts/train_v12.py --save-as $R/$N --device mps --seed $S --resume --stop-epoch 2 >> $LOG/v12_train_$N.log 2>&1
    stamp "$N attempt $tries exit $?"
  done
  stamp "trained $N: $(grep 'best epoch' $LOG/v12_train_$N.log | tail -1 | cut -c1-140)"
done
M=$R/set_V12_d128L4attn_surv_ep10_s0_1211,$R/set_V12_d128L4attn_surv_ep10_s1_1211,$R/set_V12_d128L4attn_surv_ep10_s2_1211
$PY -I -u scripts/registry.py fit 12.0.1 > $LOG/registry_fit_12.0.1_final.log 2>&1; stamp "registry fit 12.0.1 exit $?"
$PY -I -u scripts/eval_v12.py --members $M --name v12_12.0.1_ensemble --device mps > $LOG/v12_eval_12.0.1_ens.log 2>&1; stamp "ensemble eval exit $?"
stamp DONE
