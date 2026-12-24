#!/bin/bash
# 2026-12-08 multiplayer as pretrain (user: "humor me"): co-op players spoofed as solo runs (mp_as_solo.py) pretrain the V12 net, then the normal V12 solo recipe (12.0.0.0: 10 epochs one-cycle, seed 0) starts
# from those weights. Stage 1: 6 epochs on the mp rows (validated on the solo val runs); stage 2: identical to 12.0.0.0 except --init. Compare stage 2 with 12.0.0.0 (val 0.5144, test below). Version 12.3.0.0.
cd "$(dirname "$0")/.."
PY=../sts_cockpit_venv/bin/python; LOG=data/pipeline/logs; R=runs
stamp() { echo "V12CHAIN4 $* $(date '+%m-%d %H:%M')"; }
caffeinate -i -w $$ &
while pgrep -f "scripts/mp_as_solo.py" > /dev/null; do sleep 60; done
[ -f data/mp/mp_summary.json ] || { stamp "mp extraction did not finish, stopping"; exit 1; }
stamp "mp extraction finished"
run() {   # name, extra args
  local N=$1; shift; local tries=0
  while [ ! -f model_objects/$R/$N.pt ]; do
    tries=$((tries + 1)); [ $tries -gt 20 ] && { stamp "GAVE UP $N"; return 1; }
    $PY -I -u scripts/train_v12.py --save-as $R/$N --device mps --seed 0 --resume --stop-epoch 2 "$@" >> $LOG/v12_train_$N.log 2>&1
    stamp "$N attempt $tries exit $?"
  done
  stamp "trained $N: $(grep 'best epoch' $LOG/v12_train_$N.log | tail -1 | cut -c1-140)"
}
PRE=set_V12mpPre_d128L4attn_surv_ep6_s0_1208; FIN=set_V12_d128L4attn_surv_ep10_mpPre6_s0_1208
run $PRE --train-data mp --epochs 6 || exit 1
run $FIN --init $R/$PRE --epochs 10 || exit 1
$PY -I -u scripts/registry.py fit 12.3.0 > $LOG/registry_fit_12.3.0.log 2>&1; stamp "registry fit exit $?"
$PY -I -u scripts/eval_v12.py --members $R/$FIN --name v12_mppre_s0 --device mps > $LOG/v12_eval_mppre.log 2>&1; stamp "eval exit $?"
stamp DONE
