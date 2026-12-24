#!/bin/bash
# 2026-12-21 (user: "Penalty makes most sense. Is there a way for it to be data-informed? ... like how we handled the multiple copies", then "Run the pilot"). Enchantment prior pilot 12.10.1.0:
# the 12.9.3.0 recipe and data (stable split, seed 0) plus controls.EnchantPenalty (--ench-weight 1). Then, against 12.9.3.0 on the same split:
#   test eval (eval_v12, single member), registry fit, and the two enchantment checks on single-member manifests:
#   ../analyses/sts2_ench_sanity.py  (one enchantment added to each plain deck card of 900 val states: share of negative lifts per kind)
#   ../analyses/sts2_ench_calib.py   (real test runs holding each kind: observed vs predicted with / without it)
# Does not promote anything.
# Relaunched 12-21 16:57: the first run scored the penalty in eval mode and its dropout-off outputs drifted (val 0.534 -> 0.732 by epoch 3);
# EnchantPenalty now runs in training mode with matched dropout masks. The broken run's checkpoint and log are kept with the suffix _evalmode_broken.
cd "$(dirname "$0")/.."
PY=../sts_cockpit_venv/bin/python; LOG=data/pipeline/logs; R=runs; B=data/bench/ench_pilot; mkdir -p $B
stamp() { echo "ENCH_PILOT $* $(date '+%m-%d %H:%M')" | tee -a $LOG/v12_refresh.log; }
N=set_V12_d128L4attn_surv_ep10_dup1d05s300_ench1_s0_1221; BASE=set_V12_d128L4attn_surv_ep10_dup1d05s300_s0_1220; tries=0
stamp "start $N"
while [ ! -f model_objects/$R/$N.pt ]; do
  tries=$((tries + 1)); [ $tries -gt 24 ] && { stamp "GAVE UP $N"; exit 1; }
  $PY -I -u scripts/train_v12.py --save-as $R/$N --device mps --seed 0 --resume --stop-epoch 2 --dup-weight 1 --dup-k 8 --dup-every 2 --dup-min-rows 300 --dup-decay 0.5 \
      --ench-weight 1 --ench-every 2 --ench-decay 0.5 --ench-band 0.05 --ench-band-rel 0.5 --ench-min-rows 300 >> $LOG/v12_train_$N.log 2>&1
  stamp "$N attempt $tries exit $?"
done
stamp "trained $N: $(grep 'best epoch' $LOG/v12_train_$N.log | tail -1 | cut -c1-140)"
$PY -I -u scripts/registry.py fit 12.10.1 > $LOG/registry_fit_12.10.1.log 2>&1; stamp "registry fit 12.10.1 exit $?"
$PY -I -u scripts/eval_v12.py --members $R/$N --name v12_12.10.1.0 --device mps > $LOG/v12_eval_12.10.1.0.log 2>&1; stamp "12.10.1.0 eval exit $?"
for M in $N $BASE; do
  echo "{\"kind\": \"ensemble\", \"engine\": \"v12\", \"version\": \"$M\", \"members\": [\"$PWD/model_objects/$R/$M.pt\"]}" > $B/$M.json
  $PY -I ../analyses/sts2_ench_sanity.py $B/$M.json $B/sanity_$M.csv.gz 150 > $B/sanity_$M.log 2>&1; stamp "sanity $M exit $?"
  $PY -I ../analyses/sts2_ench_calib.py $B/$M.json $B/calib_$M.csv.gz 2000 > $B/calib_$M.log 2>&1; stamp "calib $M exit $?"
done
stamp "DONE"
