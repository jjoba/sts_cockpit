#!/bin/bash
# 2026-12-18 data refresh, part G (user: "Kick off the data refresh process then retrain the three seed ensemble on the 12.9.1 architecture"). After part F (pull, archive, index, split12, run seeds, mask; v0.115.0 boss rules re-validated, all acts match v0.114.0 rules):
# enchant sidecars, build_watch, snapshots, vocabulary + caches, copy-support cache rebuilt (it was built on the 12-11 data), then 12.9.2 = 12.9.1 recipe (copy prior decay 0.5, support 300 rows, K 8, every 2nd step), seeds 0, 1, 2 one after the other, registry fit, ensemble eval (bench v12_12.9.2_ensemble). Nothing is promoted.
cd "$(dirname "$0")/.."
PY=../sts_cockpit_venv/bin/python; LOG=data/pipeline/logs; R=runs
stamp() { echo "REFRESH_G $* $(date '+%m-%d %H:%M')" | tee -a $LOG/v12_refresh.log; }
caffeinate -i -w $$ &
$PY -I scripts/extract_enchant.py --workers 8 > $LOG/v12_refresh_enchant.log 2>&1 || { stamp "extract_enchant FAILED"; exit 1; }
$PY -I - >> $LOG/v12_refresh_enchant.log 2>&1 <<'PYEOF' || { stamp "enchant.csv.gz derive FAILED"; exit 1; }
import pandas as pd
b = pd.read_csv("data/snapshots/enchant2.csv.gz", dtype=str)
b["ench"] = b.ench.map(lambda s: "|".join("~".join(t.split("~")[:3]) for t in s.split("|")))
b.to_csv("data/snapshots/enchant.csv.gz", index=False, compression="gzip")
print("wrote enchant.csv.gz", len(b))
PYEOF
stamp "enchant sidecars done"
$PY -I scripts/build_watch.py > $LOG/v12_refresh_g_watch.log 2>&1; stamp "build_watch exit $?"
$PY -I scripts/make_snapshots.py --splits train,val --floors-per-run 8 --workers 8 > $LOG/v12_refresh_snap_trainval.log 2>&1 || { stamp "snapshots train/val FAILED"; exit 1; }
$PY -I scripts/make_snapshots.py --splits test --floors-per-run 999 --suffix _all --workers 8 > $LOG/v12_refresh_snap_test.log 2>&1 || { stamp "snapshots test FAILED"; exit 1; }
stamp "snapshots done"
mkdir -p data/archive_v12_1211/bench; mv data/bench/copy_support_v12.npz data/archive_v12_1211/bench/ 2>/dev/null
rm -f data/snapshots/cache/*_V12_* data/v12_vocab.json
$PY -I -u scripts/train_v12.py --prepare > $LOG/v12_refresh_prepare.log 2>&1 || { stamp "prepare FAILED"; exit 1; }
stamp "vocabulary and caches done"
for S in 0 1 2; do
  N=set_V12_d128L4attn_surv_ep10_dup1d05s300_s${S}_1218; tries=0
  while [ ! -f model_objects/$R/$N.pt ]; do
    tries=$((tries + 1)); [ $tries -gt 24 ] && { stamp "GAVE UP $N"; exit 1; }
    $PY -I -u scripts/train_v12.py --save-as $R/$N --device mps --seed $S --resume --stop-epoch 2 --dup-weight 1 --dup-k 8 --dup-every 2 --dup-min-rows 300 --dup-decay 0.5 >> $LOG/v12_train_$N.log 2>&1
    stamp "$N attempt $tries exit $?"
  done
  stamp "trained $N: $(grep 'best epoch' $LOG/v12_train_$N.log | tail -1 | cut -c1-140)"
done
$PY -I -u scripts/registry.py fit 12.9.2 > $LOG/registry_fit_12.9.2.log 2>&1; stamp "registry fit 12.9.2 exit $?"
M=$R/set_V12_d128L4attn_surv_ep10_dup1d05s300_s0_1218,$R/set_V12_d128L4attn_surv_ep10_dup1d05s300_s1_1218,$R/set_V12_d128L4attn_surv_ep10_dup1d05s300_s2_1218
$PY -I -u scripts/eval_v12.py --members $M --name v12_12.9.2_ensemble --device mps > $LOG/v12_eval_12.9.2_ens.log 2>&1; stamp "ensemble eval exit $?"
stamp "G DONE"
