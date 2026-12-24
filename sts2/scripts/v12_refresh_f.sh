#!/bin/bash
# 2026-12-18 data refresh, part F (user: "Kick off the data refresh process then retrain the three seed ensemble on the 12.9.1 architecture"): after pull_delta.py, archive the 12-11 V12 data, reindex, split12 (same parameters), run seeds, boss mask table.
# Same as part A. Snapshots, vocabulary, caches and the 12.9.2 ensemble follow in v12_refresh_g.sh once the new builds in the pull have been looked at.
cd "$(dirname "$0")/.."
PY=../sts_cockpit_venv/bin/python; LOG=data/pipeline/logs
stamp() { echo "REFRESH_F $* $(date '+%m-%d %H:%M')" | tee -a $LOG/v12_refresh.log; }
while pgrep -f "scripts/pull_delta.py" > /dev/null; do sleep 30; done
N=$(ls data/delta_2026-12-11_to_12-18_new_only.jsonl.gz 2>/dev/null) || { stamp "pull did not produce the new_only file, stopping"; exit 1; }
stamp "pull finished"
A=data/archive_v12_1211; mkdir -p $A/snapshots $A/splits $A/bench
for f in train val test_all enchant enchant2; do [ -f data/snapshots/$f.csv.gz ] && mv data/snapshots/$f.csv.gz $A/snapshots/; done
cp data/splits/split.csv.gz data/splits/split_params.json $A/splits/
cp data/v12_vocab.json scripts/boss_mask.json scripts/boss_rules.json data/bench/run_seeds.csv.gz data/bench/boss_mask_cells.csv $A/ 2>/dev/null
rm -rf data/snapshots/_parts
stamp "12-11 data archived"
$PY -I scripts/make_split.py index --workers 6 > $LOG/v12_refresh_index.log 2>&1 || { stamp "index FAILED"; exit 1; }
stamp "index done"
$PY -I scripts/make_split.py split12 > $LOG/v12_refresh_split.log 2>&1 || { stamp "split12 FAILED"; exit 1; }
stamp "split12 done"
$PY -I scripts/scan_seeds.py --workers 6 > $LOG/v12_refresh_seeds.log 2>&1 || { stamp "scan_seeds FAILED"; exit 1; }
stamp "run seeds done"
$PY -I scripts/make_boss_mask.py > $LOG/v12_refresh_mask.log 2>&1 || { stamp "make_boss_mask FAILED"; exit 1; }
stamp "F DONE"
