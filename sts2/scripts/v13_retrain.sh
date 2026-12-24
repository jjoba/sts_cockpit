#!/bin/bash
# 2026-12-23 (user: "Include dread mode data in (set as its own flag like ascension so the UI can pick it up), implement the new prior for enchantments, then retrain the full ensemble").
# 13.0.0 = V13 inputs (V12 + Dread flag; Dread runs indexed, split by hash, bosses rebuilt from the seed) + the two-sided enchantment prior (refs frozen at 12.9.3.0's real-row lifts) on the 12.9.3 recipe.
# Same raw data as 12.9.3 (the 2026-12-18 pull); standard runs keep their split part, Dread runs are assigned by hash. Seeds 0, 1, 2 one after the other; after seed 0 the enchantment checks run on it.
# Then registry fit, test eval of 13.0.0 AND of 12.9.3 on the new test split (by_mode.csv: Dread vs standard), calibration on a staging manifest (production/ensemble_13_0_0.json, not served). Nothing is promoted.
cd "$(dirname "$0")/.."
PY=../sts_cockpit_venv/bin/python; LOG=data/pipeline/logs; R=runs; B=data/bench/ench_pilot
stamp() { echo "V13 $* $(date '+%m-%d %H:%M')" | tee -a $LOG/v12_refresh.log; }
caffeinate -i -w $$ &
REFS=data/bench/ench_refs_set_V12_d128L4attn_surv_ep10_dup1d05s300_s0_1220_c87eb74d_1797766669_424263446.npz
[ -f $REFS ] || { stamp "reference file $REFS missing"; exit 1; }
A=data/archive_v12_1223; mkdir -p $A/snapshots $A/splits $A/index
if [ ! -f $A/DONE ]; then
  for f in train val test_all enchant enchant2; do [ -f data/snapshots/$f.csv.gz ] && cp -p data/snapshots/$f.csv.gz $A/snapshots/; done
  cp -p data/splits/split.csv.gz data/splits/split_params.json $A/splits/; cp -p data/index/runs_index.csv.gz $A/index/; cp -p data/v12_vocab.json $A/
  touch $A/DONE; stamp "12.9.3 data archived to $A"
fi
$PY -I scripts/make_split.py index --workers 6 > $LOG/v13_index.log 2>&1 || { stamp "index FAILED"; exit 1; }
stamp "index done ($(grep -o 'eligible rows.*' $LOG/v13_index.log | tail -1))"
$PY -I scripts/make_split.py split12 --keep-from $A/splits/split.csv.gz > $LOG/v13_split.log 2>&1 || { stamp "split12 FAILED"; exit 1; }
$PY -I - >> $LOG/v13_split.log 2>&1 <<PYEOF || { stamp "split check FAILED"; exit 1; }
import pandas as pd
sp = pd.read_csv("data/splits/split.csv.gz", usecols=["run_hash", "split", "game_mode"]).set_index("run_hash")
o = pd.read_csv("$A/splits/split.csv.gz", usecols=["run_hash", "split"]).set_index("run_hash")["split"]
k = sp.index.isin(o.index); assert (sp["split"][k] == o.reindex(sp.index[k])).all(), "a 12.9.3 run changed part"
assert (sp["game_mode"][~k] == "dread").mean() > 0.95, "new runs should be the Dread runs"
print("12.9.3 runs kept their part:", int(k.sum()), "of", len(o), "| new runs:", int((~k).sum()), sp[~k].groupby(["game_mode", "split"]).size().to_dict())
PYEOF
stamp "split done ($(grep -o 'new runs: .*' $LOG/v13_split.log | tail -1 | cut -c1-120))"
$PY -I scripts/extract_enchant.py --workers 8 > $LOG/v13_enchant.log 2>&1 || { stamp "extract_enchant FAILED"; exit 1; }
$PY -I - >> $LOG/v13_enchant.log 2>&1 <<'PYEOF' || { stamp "enchant.csv.gz derive FAILED"; exit 1; }
import pandas as pd
b = pd.read_csv("data/snapshots/enchant2.csv.gz", dtype=str)
b["ench"] = b.ench.map(lambda s: "|".join("~".join(t.split("~")[:3]) for t in s.split("|")))
b.to_csv("data/snapshots/enchant.csv.gz", index=False, compression="gzip")
print("wrote enchant.csv.gz", len(b))
PYEOF
stamp "enchant sidecars done"
$PY -I scripts/build_watch.py > $LOG/v13_watch.log 2>&1; stamp "build_watch exit $?"
rm -rf data/snapshots/_parts
$PY -I scripts/make_snapshots.py --splits train,val --floors-per-run 8 --workers 8 > $LOG/v13_snap_trainval.log 2>&1 || { stamp "snapshots train/val FAILED"; exit 1; }
$PY -I scripts/make_snapshots.py --splits test --floors-per-run 999 --suffix _all --workers 8 > $LOG/v13_snap_test.log 2>&1 || { stamp "snapshots test FAILED"; exit 1; }
stamp "snapshots done"
rm -f data/snapshots/cache/*_V13_* data/v12_vocab.json
$PY -I -u scripts/train_v12.py --prepare > $LOG/v13_prepare.log 2>&1 || { stamp "prepare FAILED"; exit 1; }
stamp "vocabulary and caches done"
FLAGS="--dup-weight 1 --dup-k 8 --dup-every 2 --dup-min-rows 300 --dup-decay 0.5 --ench-weight 1 --ench-every 2 --ench-band 0.05 --ench-band-rel 0.5 --ench-min-rows 300 --ench-two-sided --ench-refs-file $REFS --clip-norm 5"
M=""
for S in 0 1 2; do
  N=set_V13_d128L4attn_surv_ep10_dup1d05s300_ench2s_s${S}_1223; tries=0
  while [ ! -f model_objects/$R/$N.pt ]; do
    tries=$((tries + 1)); [ $tries -gt 24 ] && { stamp "GAVE UP $N"; exit 1; }
    $PY -I -u scripts/train_v12.py --save-as $R/$N --device mps --seed $S --resume --stop-epoch 2 $FLAGS >> $LOG/v12_train_$N.log 2>&1
    stamp "$N attempt $tries exit $?"
  done
  stamp "trained $N: $(grep 'best epoch' $LOG/v12_train_$N.log | tail -1 | cut -c1-140)"
  M="$M${M:+,}$R/$N"
  if [ $S = 0 ]; then   # enchantment checks on seed 0 (the lift sizes are what failed in 12.10.1.0 / 12.10.2.0)
    echo "{\"kind\": \"ensemble\", \"engine\": \"v12\", \"version\": \"13.0.0.0\", \"members\": [\"$PWD/model_objects/$R/$N.pt\"]}" > $B/$N.json
    $PY -I ../analyses/sts2_ench_sanity.py $B/$N.json $B/sanity_$N.csv.gz 150 > $B/sanity_$N.log 2>&1; stamp "sanity 13.0.0.0 exit $?"
    $PY -I ../analyses/sts2_ench_calib.py $B/$N.json $B/calib_$N.csv.gz 2000 > $B/calib_$N.log 2>&1; stamp "calib 13.0.0.0 exit $?"
  fi
done
$PY -I -u scripts/registry.py fit 13.0.0 > $LOG/registry_fit_13.0.0.log 2>&1; stamp "registry fit 13.0.0 exit $?"
$PY -I -u scripts/eval_v12.py --members $M --name v13_13.0.0_ensemble --device mps > $LOG/v13_eval_13.0.0_ens.log 2>&1; stamp "13.0.0 eval exit $?"
P=production/ensemble; M1=$P/set_V12_d128L4attn_surv_ep10_dup1d05s300_s0_1220,$P/set_V12_d128L4attn_surv_ep10_dup1d05s300_s1_1220,$P/set_V12_d128L4attn_surv_ep10_dup1d05s300_s2_1220
$PY -I -u scripts/eval_v12.py --members $M1 --name v12_12.9.3_ensemble_split1223 --device mps > $LOG/v13_eval_12.9.3_split1223.log 2>&1; stamp "12.9.3 eval on the 13.0.0 split exit $?"
$PY -I - <<PYEOF
import json
m = "$M".split(",")
json.dump({"kind": "ensemble", "engine": "v12", "version": "13.0.0", "members": ["../" + p + ".pt" for p in m], "note": "staging manifest for the 13.0.0 calibration fit; not served (the UI lists ensemble.json and the archived ensembles only)"},
          open("model_objects/production/ensemble_13_0_0.json", "w"), indent=1)
PYEOF
$PY -I -u scripts/calibration_v12.py --manifest model_objects/production/ensemble_13_0_0.json --cache data/bench/v13_13.0.0_ensemble/test_probs.npz > $LOG/calibration_13.0.0.log 2>&1; stamp "13.0.0 calibration exit $?"
stamp "DONE"
