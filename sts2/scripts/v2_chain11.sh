#!/bin/bash
# 2026-11-28: two more seeds of V9 (seeds 1 and 2; seed 0 is set_V9_d128L4attn_surv_s0_1128) for a 3-member ensemble, trained on the upgraded stack (torch 2.15, numpy 2, pandas 3).
# Same recipe as chain 10. One seed at a time (two at once thrash the 18 GB machine). Each process stops after 2 epochs (--stop-epoch 2, exit code 3) and is restarted with --resume, which also
# bounds any memory growth and means a crash costs one epoch; up to 8 restarts per seed.
cd "$(dirname "$0")/.."
PY=../sts_cockpit_venv/bin/python; LOG=data/pipeline/logs; R=runs
stamp() { echo "V2CHAIN11 $* $(date '+%m-%d %H:%M')"; }
for s in 1 2; do
  n=set_V9_d128L4attn_surv_s${s}_1128
  tries=0
  while [ ! -f model_objects/$R/$n.pt ]; do
    tries=$((tries + 1)); [ $tries -gt 8 ] && { stamp "GAVE UP $n"; exit 1; }
    $PY -I -u scripts/train_set.py --save-as $R/$n --device mps --d 128 --layers 4 --pool attn --head survival --features V9 --seed $s --resume --stop-epoch 2 >> $LOG/v2_train_$n.log 2>&1
    stamp "$n attempt $tries exit $?"
  done
  stamp "trained $n: $(grep 'finetune (all floors)' $LOG/v2_train_$n.log | cut -c1-120)"
done
stamp DONE
