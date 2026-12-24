#!/bin/bash
# 2026-12-16 (user: "Launch training for both seeds"): seeds 1 and 2 of 12.9.1 (copy prior decay 0.5, support 300 rows (first version said decay 1.0 / 12.9.1; the user corrected it and it was restarted), K 8, every 2nd step), run one after the other.
# Then registry fit and the 3-member ensemble eval (bench v12_12.9.1_ensemble). Nothing is promoted.
cd "$(dirname "$0")/.."
PY=../sts_cockpit_venv/bin/python; LOG=data/pipeline/logs; R=runs
stamp() { echo "V12CHAIN8 $* $(date '+%m-%d %H:%M')" | tee -a $LOG/v12_refresh.log; }
caffeinate -i -w $$ &
for S in 1 2; do
  N=set_V12_d128L4attn_surv_ep10_dup1d05s300_s${S}_1216; tries=0
  while [ ! -f model_objects/$R/$N.pt ]; do
    tries=$((tries + 1)); [ $tries -gt 24 ] && { stamp "GAVE UP $N"; exit 1; }
    $PY -I -u scripts/train_v12.py --save-as $R/$N --device mps --seed $S --resume --stop-epoch 2 --dup-weight 1 --dup-k 8 --dup-every 2 --dup-min-rows 300 --dup-decay 0.5 >> $LOG/v12_train_$N.log 2>&1
    stamp "$N attempt $tries exit $?"
  done
  stamp "trained $N: $(grep 'best epoch' $LOG/v12_train_$N.log | tail -1 | cut -c1-140)"
done
M=$R/set_V12_d128L4attn_surv_ep10_dup1d05s300_s0_1214,$R/set_V12_d128L4attn_surv_ep10_dup1d05s300_s1_1216,$R/set_V12_d128L4attn_surv_ep10_dup1d05s300_s2_1216
$PY -I -u scripts/registry.py fit 12.9.1 > $LOG/registry_fit_12.9.1_final.log 2>&1; stamp "registry fit 12.9.1 exit $?"
$PY -I -u scripts/eval_v12.py --members $M --name v12_12.9.1_ensemble --device mps > $LOG/v12_eval_12.9.1_ens.log 2>&1; stamp "ensemble eval exit $?"
stamp DONE
