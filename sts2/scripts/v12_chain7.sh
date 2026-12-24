#!/bin/bash
# 2026-12-14 (user: "try the stricter version, then lower the support threshold for both the original and stricter versions"): three copy-prior pilots, seed 0, 12.6.1.0 recipe otherwise (weight 1, K 8, margin 0, every 2nd step):
#   12.7.1.0 decay 0.5, support 1000 rows | 12.8.1.0 decay 1.0, support 300 rows | 12.9.1.0 decay 0.5, support 300 rows. Each: registry fit, test eval, duplicate-effects table. Nothing is promoted.
cd "$(dirname "$0")/.."
PY=../sts_cockpit_venv/bin/python; LOG=data/pipeline/logs; R=runs
stamp() { echo "V12CHAIN7 $* $(date '+%m-%d %H:%M')" | tee -a $LOG/v12_refresh.log; }
caffeinate -i -w $$ &
run() {   # name, tag, extra args
  local N=$1 T=$2; shift 2; local tries=0
  while [ ! -f model_objects/$R/$N.pt ]; do
    tries=$((tries + 1)); [ $tries -gt 24 ] && { stamp "GAVE UP $N"; return 1; }
    $PY -I -u scripts/train_v12.py --save-as $R/$N --device mps --seed 0 --resume --stop-epoch 2 --dup-weight 1 --dup-k 8 --dup-every 2 "$@" >> $LOG/v12_train_$N.log 2>&1
    stamp "$N attempt $tries exit $?"
  done
  stamp "trained $N: $(grep 'best epoch' $LOG/v12_train_$N.log | tail -1 | cut -c1-140)"
  $PY -I -u scripts/registry.py fit $T > $LOG/registry_fit_$T.log 2>&1; stamp "registry fit $T exit $?"
  $PY -I -u scripts/eval_v12.py --members $R/$N --name v12_$T --device mps > $LOG/v12_eval_$T.log 2>&1; stamp "eval $T exit $?"
  $PY -I -u ../analyses/sts2_v12_duplicate_effects.py data/bench/v12_dup_$T.csv $R/$N 200 > $LOG/dup_$T.log 2>&1; stamp "duplicate effects $T exit $?"
}
run set_V12_d128L4attn_surv_ep10_dup1d05_s0_1214 12.7.1 --dup-decay 0.5
run set_V12_d128L4attn_surv_ep10_dup1s300_s0_1214 12.8.1 --dup-min-rows 300
run set_V12_d128L4attn_surv_ep10_dup1d05s300_s0_1214 12.9.1 --dup-decay 0.5 --dup-min-rows 300
stamp DONE
