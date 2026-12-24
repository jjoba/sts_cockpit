#!/bin/bash
# 2026-12-11 data refresh, part C: vocabulary + caches (with the v0.115 era, era table stored in the vocabulary) and the three capacity pilots; the data steps of part B are already done.
cd "$(dirname "$0")/.."
PY=../sts_cockpit_venv/bin/python; LOG=data/pipeline/logs; R=runs
stamp() { echo "REFRESH_C $* $(date '+%m-%d %H:%M')" | tee -a $LOG/v12_refresh.log; }
caffeinate -i -w $$ &
rm -f data/snapshots/cache/*_V12_*
rm -f data/v12_vocab.json
$PY -I -u scripts/train_v12.py --prepare > $LOG/v12_refresh_prepare.log 2>&1 || { stamp "prepare FAILED"; exit 1; }
stamp "vocabulary and caches done"
run() {   # name, tag, extra args
  local N=$1 T=$2; shift 2; local tries=0
  while [ ! -f model_objects/$R/$N.pt ]; do
    tries=$((tries + 1)); [ $tries -gt 24 ] && { stamp "GAVE UP $N"; return 1; }
    $PY -I -u scripts/train_v12.py --save-as $R/$N --device mps --seed 0 --resume --stop-epoch 2 "$@" >> $LOG/v12_train_$N.log 2>&1
    stamp "$N attempt $tries exit $?"
  done
  stamp "trained $N: $(grep 'best epoch' $LOG/v12_train_$N.log | tail -1 | cut -c1-140)"
  $PY -I -u scripts/registry.py fit $T > $LOG/registry_fit_$T.log 2>&1; stamp "registry fit $T exit $?"
  $PY -I -u scripts/eval_v12.py --members $R/$N --name v12_$T --device mps > $LOG/v12_eval_$T.log 2>&1; stamp "eval $T exit $?"
}
run set_V12_d128L4attn_surv_ep10_s0_1211 12.0.1
run set_V12_d128L6attn_surv_ep10_s0_1211 12.4.1 --layers 6
run set_V12_d256L4attn_surv_ep10_s0_1211 12.5.1 --d 256
stamp DONE
