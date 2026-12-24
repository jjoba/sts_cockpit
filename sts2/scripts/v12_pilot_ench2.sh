#!/bin/bash
# 2026-12-22 (user: "Yes, build and launch it"). Enchantment prior pilot 2, 12.10.2.0: as v12_pilot_ench.sh (12.10.1.0), but
#   - references frozen at 12.9.3.0's real-row lifts (--ench-ref-model; 12.10.1.0's live self-references ran away: Clone +41, Royally Approved +51 win points, NaN in epoch 6)
#   - gradient clip 5 and a skip-step guard on non-finite gradients (train_v12 --clip-norm; the log shows the max gradient norm per 500 steps)
# Then test eval, registry fit and the two enchantment checks against 12.9.3.0 (its check outputs from the first pilot are reused). Does not promote anything.
cd "$(dirname "$0")/.."
PY=../sts_cockpit_venv/bin/python; LOG=data/pipeline/logs; R=runs; B=data/bench/ench_pilot; mkdir -p $B
stamp() { echo "ENCH_PILOT2 $* $(date '+%m-%d %H:%M')" | tee -a $LOG/v12_refresh.log; }
N=set_V12_d128L4attn_surv_ep10_dup1d05s300_ench1fz_s0_1222; BASE=set_V12_d128L4attn_surv_ep10_dup1d05s300_s0_1220; tries=0
stamp "start $N"
while [ ! -f model_objects/$R/$N.pt ]; do
  tries=$((tries + 1)); [ $tries -gt 24 ] && { stamp "GAVE UP $N"; exit 1; }
  $PY -I -u scripts/train_v12.py --save-as $R/$N --device mps --seed 0 --resume --stop-epoch 2 --dup-weight 1 --dup-k 8 --dup-every 2 --dup-min-rows 300 --dup-decay 0.5 \
      --ench-weight 1 --ench-every 2 --ench-decay 0.5 --ench-band 0.05 --ench-band-rel 0.5 --ench-min-rows 300 --ench-ref-model $R/$BASE --clip-norm 5 >> $LOG/v12_train_$N.log 2>&1
  stamp "$N attempt $tries exit $?"
done
stamp "trained $N: $(grep 'best epoch' $LOG/v12_train_$N.log | tail -1 | cut -c1-140)"
$PY -I -u scripts/registry.py fit 12.10.2 > $LOG/registry_fit_12.10.2.log 2>&1; stamp "registry fit 12.10.2 exit $?"
$PY -I -u scripts/eval_v12.py --members $R/$N --name v12_12.10.2.0 --device mps > $LOG/v12_eval_12.10.2.0.log 2>&1; stamp "12.10.2.0 eval exit $?"
echo "{\"kind\": \"ensemble\", \"engine\": \"v12\", \"version\": \"$N\", \"members\": [\"$PWD/model_objects/$R/$N.pt\"]}" > $B/$N.json
$PY -I ../analyses/sts2_ench_sanity.py $B/$N.json $B/sanity_$N.csv.gz 150 > $B/sanity_$N.log 2>&1; stamp "sanity $N exit $?"
$PY -I ../analyses/sts2_ench_calib.py $B/$N.json $B/calib_$N.csv.gz 2000 > $B/calib_$N.log 2>&1; stamp "calib $N exit $?"
stamp "DONE"
