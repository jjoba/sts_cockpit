#!/bin/bash
# 2026-12-11 data refresh, part B + pilots. Waits for part A (v12_refresh_a.sh), then: enchant sidecars, snapshots (train / val 8 floors per run, test every floor), vocabulary (mod / test ids removed, mod_ids.py)
# and cached design matrices (train_v12.py --prepare), then three single-seed pilots on the SAME refreshed data, recipe of 12.0.0.0 (10 epochs one-cycle, 4 floors per run per epoch, accum 4, seed 0):
#   12.0.1.0  base architecture (d128, 4 layers)      12.4.1.0  6 layers (d128)      12.5.1.0  width 256 (4 layers)
# each followed by registry fit and a test eval (bench v12_<tag>). Nothing is promoted.
cd "$(dirname "$0")/.."
PY=../sts_cockpit_venv/bin/python; LOG=data/pipeline/logs; R=runs
stamp() { echo "REFRESH_B $* $(date '+%m-%d %H:%M')" | tee -a $LOG/v12_refresh.log; }
caffeinate -i -w $$ &
while pgrep -f "scripts/v12_refresh_a.sh" > /dev/null; do sleep 30; done
grep -q "A DONE" $LOG/v12_refresh.log || { stamp "part A did not finish, stopping"; exit 1; }
$PY -I scripts/extract_enchant.py --workers 8 > $LOG/v12_refresh_enchant.log 2>&1 || { stamp "extract_enchant FAILED"; exit 1; }
$PY -I - >> $LOG/v12_refresh_enchant.log 2>&1 <<'PYEOF' || { stamp "enchant.csv.gz derive FAILED"; exit 1; }
import pandas as pd
b = pd.read_csv("data/snapshots/enchant2.csv.gz", dtype=str)
b["ench"] = b.ench.map(lambda s: "|".join("~".join(t.split("~")[:3]) for t in s.split("|")))
b.to_csv("data/snapshots/enchant.csv.gz", index=False, compression="gzip")
print("wrote enchant.csv.gz", len(b))
PYEOF
stamp "enchant sidecars done"
$PY -I scripts/make_snapshots.py --splits train,val --floors-per-run 8 --workers 8 > $LOG/v12_refresh_snap_trainval.log 2>&1 || { stamp "snapshots train/val FAILED"; exit 1; }
$PY -I scripts/make_snapshots.py --splits test --floors-per-run 999 --suffix _all --workers 8 > $LOG/v12_refresh_snap_test.log 2>&1 || { stamp "snapshots test FAILED"; exit 1; }
stamp "snapshots done"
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
