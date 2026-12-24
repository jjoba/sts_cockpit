#!/bin/bash
# 2026-12-07 queued after v12_chain1 (V12 seeds 0-2): (1) eval_v12.py on the three seeds, (2) registry fit 12.0.0, (3) the 20-epoch pilot: same recipe as 12.0.0.0 but --epochs 20, seed 0 (version 12.1.0.0), to test
# whether the flat last epochs of the 10-epoch run were the one-cycle schedule or convergence (outstanding_experiments.md). Steps 1-2 failing does not stop step 3. Nothing is promoted here.
cd "$(dirname "$0")/.."
PY=../sts_cockpit_venv/bin/python; LOG=data/pipeline/logs; R=runs
stamp() { echo "V12CHAIN2 $* $(date '+%m-%d %H:%M')"; }
caffeinate -i -w $$ &
while pgrep -f "scripts/v12_chain1.sh" > /dev/null; do sleep 60; done
ls model_objects/$R/set_V12_d128L4attn_surv_ep10_s{0,1,2}_1206.pt > /dev/null 2>&1 || { stamp "V12 seeds not all trained, stopping"; exit 1; }
stamp "chain1 finished"
M=$R/set_V12_d128L4attn_surv_ep10_s0_1206,$R/set_V12_d128L4attn_surv_ep10_s1_1206,$R/set_V12_d128L4attn_surv_ep10_s2_1206
$PY -I -u scripts/eval_v12.py --members $M --name v12_ensemble --device mps > $LOG/v12_eval.log 2>&1; stamp "eval_v12 exit $?"
$PY -I -u scripts/registry.py fit 12.0.0 > $LOG/registry_fit_12.0.0_final.log 2>&1; stamp "registry fit exit $?"
N=set_V12_d128L4attn_surv_ep20_s0_1207; tries=0
while [ ! -f model_objects/$R/$N.pt ]; do
  tries=$((tries + 1)); [ $tries -gt 24 ] && { stamp "GAVE UP $N"; break; }
  $PY -I -u scripts/train_v12.py --save-as $R/$N --device mps --seed 0 --epochs 20 --resume --stop-epoch 2 >> $LOG/v12_train_$N.log 2>&1
  stamp "$N attempt $tries exit $?"
done
stamp "trained $N: $(grep 'best epoch' $LOG/v12_train_$N.log | tail -1 | cut -c1-140)"
stamp DONE
