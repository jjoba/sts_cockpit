#!/bin/bash
# 2026-12-20 (user: "Push 12.9.1 back into production. We're going to retrain 12.9.2 using the new splits ... Fire up the queue for training"). Part H: same data as part G (the 2026-12-18 pull, same index),
# re-split with the stable make_split (runs of the 12-11 split keep their part, the 62,774 new runs go by blake2b hash), so 12.9.1 can be scored on test runs it never trained on.
# Archives the 12-18 split / snapshots / vocabulary / copy-support cache (12.9.2's data) to data/archive_v12_1218, rebuilds snapshots, vocabulary and caches, then 12.9.3 = 12.9.2 recipe (copy prior decay 0.5,
# support 300 rows, K 8, every 2nd step), seeds 0, 1, 2 one after the other, registry fit, test eval of 12.9.3 AND of 12.9.1 on the same test split (like-for-like). Nothing is promoted.
# The enchantment sidecars cover every run of the index and are reused (same run set).
cd "$(dirname "$0")/.."
PY=../sts_cockpit_venv/bin/python; LOG=data/pipeline/logs; R=runs
stamp() { echo "RETRAIN_H $* $(date '+%m-%d %H:%M')" | tee -a $LOG/v12_refresh.log; }
caffeinate -i -w $$ &
A=data/archive_v12_1218; mkdir -p $A/snapshots $A/splits $A/bench
for f in train val test_all; do [ -f data/snapshots/$f.csv.gz ] && mv data/snapshots/$f.csv.gz $A/snapshots/; done
cp data/splits/split.csv.gz data/splits/split_params.json $A/splits/
cp data/v12_vocab.json data/bench/run_seeds.csv.gz $A/ 2>/dev/null
mv data/bench/copy_support_v12.npz $A/bench/ 2>/dev/null
rm -rf data/snapshots/_parts
stamp "12-18 split data archived"
$PY -I scripts/make_split.py split12 --keep-from data/archive_v12_1211/splits/split.csv.gz > $LOG/v12_retrain_h_split.log 2>&1 || { stamp "split12 FAILED"; exit 1; }
$PY -I - >> $LOG/v12_retrain_h_split.log 2>&1 <<'PYEOF' || { stamp "run_seeds split column FAILED"; exit 1; }
import pandas as pd
sp = pd.read_csv("data/splits/split.csv.gz", usecols=["run_hash", "split"]).set_index("run_hash")["split"]
o = pd.read_csv("data/archive_v12_1211/splits/split.csv.gz", usecols=["run_hash", "split"]).set_index("run_hash")["split"]
k = sp.index.isin(o.index); assert (sp[k] == o.reindex(sp.index[k])).all(), "a 12-11 run changed part"
print("12-11 runs kept their part:", int(k.sum()), " new runs:", int((~k).sum()), sp[~k].value_counts().to_dict())
s = pd.read_csv("data/bench/run_seeds.csv.gz"); s["split"] = s["run_hash"].map(sp).fillna(s["split"]); s.to_csv("data/bench/run_seeds.csv.gz", index=False, compression="gzip")
print("run_seeds split column updated", len(s))
PYEOF
stamp "stable split done"
$PY -I scripts/make_snapshots.py --splits train,val --floors-per-run 8 --workers 8 > $LOG/v12_retrain_h_snap_trainval.log 2>&1 || { stamp "snapshots train/val FAILED"; exit 1; }
$PY -I scripts/make_snapshots.py --splits test --floors-per-run 999 --suffix _all --workers 8 > $LOG/v12_retrain_h_snap_test.log 2>&1 || { stamp "snapshots test FAILED"; exit 1; }
stamp "snapshots done"
rm -f data/snapshots/cache/*_V12_* data/v12_vocab.json
$PY -I -u scripts/train_v12.py --prepare > $LOG/v12_retrain_h_prepare.log 2>&1 || { stamp "prepare FAILED"; exit 1; }
stamp "vocabulary and caches done"
for S in 0 1 2; do
  N=set_V12_d128L4attn_surv_ep10_dup1d05s300_s${S}_1220; tries=0
  while [ ! -f model_objects/$R/$N.pt ]; do
    tries=$((tries + 1)); [ $tries -gt 24 ] && { stamp "GAVE UP $N"; exit 1; }
    $PY -I -u scripts/train_v12.py --save-as $R/$N --device mps --seed $S --resume --stop-epoch 2 --dup-weight 1 --dup-k 8 --dup-every 2 --dup-min-rows 300 --dup-decay 0.5 >> $LOG/v12_train_$N.log 2>&1
    stamp "$N attempt $tries exit $?"
  done
  stamp "trained $N: $(grep 'best epoch' $LOG/v12_train_$N.log | tail -1 | cut -c1-140)"
done
$PY -I -u scripts/registry.py fit 12.9.3 > $LOG/registry_fit_12.9.3.log 2>&1; stamp "registry fit 12.9.3 exit $?"
M=$R/set_V12_d128L4attn_surv_ep10_dup1d05s300_s0_1220,$R/set_V12_d128L4attn_surv_ep10_dup1d05s300_s1_1220,$R/set_V12_d128L4attn_surv_ep10_dup1d05s300_s2_1220
$PY -I -u scripts/eval_v12.py --members $M --name v12_12.9.3_ensemble --device mps > $LOG/v12_eval_12.9.3_ens.log 2>&1; stamp "12.9.3 eval exit $?"
P=production/ensemble; M1=$P/set_V12_d128L4attn_surv_ep10_dup1d05s300_s0_1214,$P/set_V12_d128L4attn_surv_ep10_dup1d05s300_s1_1216,$P/set_V12_d128L4attn_surv_ep10_dup1d05s300_s2_1216
$PY -I -u scripts/eval_v12.py --members $M1 --name v12_12.9.1_ensemble_split1220 --device mps > $LOG/v12_eval_12.9.1_split1220.log 2>&1; stamp "12.9.1 eval on the stable split exit $?"
stamp "H DONE"
