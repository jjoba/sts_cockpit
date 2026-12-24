#!/bin/bash
# V12 data build (2026-12-06): archive the pre-V12 snapshots, enchantment sidecars for the new split, snapshots (train / val 8 floors per run, test every floor).
# Split is written by `make_split.py split12`, boss masks by make_boss_mask.py, run_seeds by scan_seeds.py (all done before this script).
cd "$(dirname "$0")/.."
PY=../sts_cockpit_venv/bin/python
LOG=data/pipeline/logs
stamp() { echo "V12DATA $* $(date '+%m-%d %H:%M')" | tee -a $LOG/v12_data.log; }
stamp start
mkdir -p data/archive_pre_v12/snapshots
for f in pretrain finetune finetune_all test test_all; do [ -f data/snapshots/$f.csv.gz ] && mv data/snapshots/$f.csv.gz data/archive_pre_v12/snapshots/; done
[ -f data/pretrain_vocab.json ] && cp data/pretrain_vocab.json data/archive_pre_v12/
[ -d data/snapshots/_parts ] && rm -rf data/snapshots/_parts
stamp "old snapshots archived"
$PY -I scripts/extract_enchant.py --workers 8 > $LOG/v12_extract_enchant.log 2>&1 || { stamp "extract_enchant FAILED"; exit 1; }
$PY -I - >> $LOG/v12_extract_enchant.log 2>&1 <<'PYEOF' || { stamp "enchant.csv.gz derive FAILED"; exit 1; }
import pandas as pd
b = pd.read_csv("data/snapshots/enchant2.csv.gz", dtype=str)
b["ench"] = b.ench.map(lambda s: "|".join("~".join(t.split("~")[:3]) for t in s.split("|")))   # the V8 file = the same entries without the amount
b.to_csv("data/snapshots/enchant.csv.gz", index=False, compression="gzip")
print("wrote enchant.csv.gz", len(b))
PYEOF
stamp "enchant sidecar done"
$PY -I scripts/make_snapshots.py --splits train,val --floors-per-run 8 --workers 8 > $LOG/v12_snap_trainval.log 2>&1 || { stamp "snapshots train/val FAILED"; exit 1; }
stamp "train/val snapshots done"
$PY -I scripts/make_snapshots.py --splits test --floors-per-run 999 --suffix _all --workers 8 > $LOG/v12_snap_test.log 2>&1 || { stamp "snapshots test FAILED"; exit 1; }
stamp "test_all snapshots done"
stamp DONE
