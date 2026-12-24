#!/bin/bash
# 2026-12-11 refresh, part D: register v0.115.0 (boss rebuild check -> boss_rules.json, build_watch), mask table, snapshots again (v0.115 bosses are no longer blank), then part C (vocabulary, caches, pilots).
cd "$(dirname "$0")/.."
PY=../sts_cockpit_venv/bin/python; LOG=data/pipeline/logs
stamp() { echo "REFRESH_D $* $(date '+%m-%d %H:%M')" | tee -a $LOG/v12_refresh.log; }
$PY -I scripts/scan_seeds.py --builds v0.115.0 --out data/bench/run_seeds_pending.csv.gz --workers 6 > $LOG/v12_refresh_d_scan.log 2>&1 || { stamp "scan FAILED"; exit 1; }
$PY -I - > $LOG/v12_refresh_d_validate.log 2>&1 <<'PYEOF' || { stamp "validate FAILED"; exit 1; }
import sys; sys.path.insert(0, "scripts")
import boss_rules as br
out = br.validate("data/bench/run_seeds_pending.csv.gz", ["v0.115.0"], verbose=False)
for b, o in out.items(): print(b, "valid_through", o["valid_through"], o["why"], "rules", o["rules"])
PYEOF
stamp "v0.115 boss rebuild checked: $(cat $LOG/v12_refresh_d_validate.log | tail -n 1)"
$PY -I scripts/build_watch.py > $LOG/v12_refresh_d_watch.log 2>&1; stamp "build_watch exit $?"
$PY -I scripts/make_boss_mask.py > $LOG/v12_refresh_d_mask.log 2>&1 || { stamp "make_boss_mask FAILED"; exit 1; }
$PY -I scripts/make_snapshots.py --splits train,val --floors-per-run 8 --workers 8 > $LOG/v12_refresh_snap_trainval.log 2>&1 || { stamp "snapshots train/val FAILED"; exit 1; }
$PY -I scripts/make_snapshots.py --splits test --floors-per-run 999 --suffix _all --workers 8 > $LOG/v12_refresh_snap_test.log 2>&1 || { stamp "snapshots test FAILED"; exit 1; }
stamp "snapshots redone, D DONE"
exec scripts/v12_refresh_c.sh
