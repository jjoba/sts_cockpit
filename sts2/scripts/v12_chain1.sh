#!/bin/bash
# 2026-12-06 V12 ensemble: one stage, build era + per-build delta, split 80/10/10 (make_split.py split12), snapshots train/val 8 floors per run, test every floor, bosses masked by boss_mask.json.
# Waits for v12_data.sh, prepares the vocabulary and cached design matrices once, then trains three seeds (10 epochs, one-cycle, 4 floors per run and epoch, accum 4), one process at a time
# (restart with resume every 2 epochs bounds the memory growth; the cache makes a restart cheap). Evaluation on test_all is a separate step (eval_v12.py). Nothing is promoted here.
cd "$(dirname "$0")/.."
PY=../sts_cockpit_venv/bin/python; LOG=data/pipeline/logs; R=runs
stamp() { echo "V12CHAIN1 $* $(date '+%m-%d %H:%M')"; }
caffeinate -i -w $$ &
while pgrep -f "scripts/v12_data.sh" > /dev/null; do sleep 30; done
grep -q "V12DATA DONE" $LOG/v12_data.log || { stamp "data build did not finish, stopping"; exit 1; }
stamp "data build finished"
if [ ! -f data/v12_vocab.json ] || ! ls data/snapshots/cache/val_V12_*_X.npz > /dev/null 2>&1; then
  $PY -I -u scripts/train_v12.py --prepare > $LOG/v12_prepare.log 2>&1 || { stamp "prepare FAILED"; exit 1; }
  stamp "vocabulary and caches done"
fi
run() {   # name, seed
  local N=$1; local S=$2; local tries=0
  while [ ! -f model_objects/$R/$N.pt ]; do
    tries=$((tries + 1)); [ $tries -gt 16 ] && { stamp "GAVE UP $N"; break; }
    $PY -I -u scripts/train_v12.py --save-as $R/$N --device mps --seed $S --resume --stop-epoch 2 >> $LOG/v12_train_$N.log 2>&1
    stamp "$N attempt $tries exit $?"
  done
  stamp "trained $N: $(grep 'best epoch' $LOG/v12_train_$N.log | tail -1 | cut -c1-140)"
}
for S in 0 1 2; do run set_V12_d128L4attn_surv_ep10_s${S}_1206 $S; done
stamp DONE
