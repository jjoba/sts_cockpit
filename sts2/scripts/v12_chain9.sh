#!/bin/bash
# 2026-12-16 (user, going to sleep: "Promote the new ensemble to prod when it's done"): waits for v12_chain8.sh (seeds 1 and 2 of 12.9.1, registry fit, ensemble eval), fits the Platt calibration on the 12.9.1 ensemble,
# and promotes it with scripts/promote_v12_2.py. Holds (no promotion) if chain8 failed, a file is missing, or the ensemble's test log loss is worse than 12.0.1's by more than 0.002 on any head.
cd "$(dirname "$0")/.."
PY=../sts_cockpit_venv/bin/python; LOG=data/pipeline/logs; P=model_objects/production
stamp() { echo "V12CHAIN9 $* $(date '+%m-%d %H:%M')" | tee -a $LOG/v12_refresh.log; }
caffeinate -i -w $$ &
until grep -q "^V12CHAIN8 DONE" $LOG/v12_refresh.log; do
  grep -q "V12CHAIN8 GAVE UP" $LOG/v12_refresh.log && { stamp "HOLD: chain8 gave up"; exit 1; }
  sleep 120
done
S=data/bench/v12_12.9.1_ensemble/summary.json
[ -f $S ] || { stamp "HOLD: no ensemble summary"; exit 1; }
for m in set_V12_d128L4attn_surv_ep10_dup1d05s300_s0_1214 set_V12_d128L4attn_surv_ep10_dup1d05s300_s1_1216 set_V12_d128L4attn_surv_ep10_dup1d05s300_s2_1216; do
  [ -f model_objects/runs/$m.pt ] || { stamp "HOLD: missing $m"; exit 1; }
  cp -n model_objects/runs/$m.pt $P/ensemble/$m.pt
done
$PY -I - <<'PY' || { echo "V12CHAIN9 HOLD: ensemble worse than 12.0.1 by more than 0.002 on a head (no promotion) $(date '+%m-%d %H:%M')" | tee -a data/pipeline/logs/v12_refresh.log; exit 1; }
import json, sys
a = json.load(open("data/bench/v12_12.9.1_ensemble/summary.json"))["ensemble"]; b = json.load(open("data/bench/v12_12.0.1_ensemble/summary.json"))["ensemble"]
d = {h: a[h]["log_loss"] - b[h]["log_loss"] for h in a}; print(d); sys.exit(0 if max(d.values()) <= 0.002 else 1)
PY
$PY - <<'PY'
import json
m = json.load(open("model_objects/production/ensemble.json")); m["members"] = [f"ensemble/set_V12_d128L4attn_surv_ep10_dup1d05s300_s{s}_{d}.pt" for s, d in ((0, 1214), (1, 1216), (2, 1216))]
m["version"] = "12.9.1"; json.dump(m, open("model_objects/production/ensemble_v12_2.json", "w"), indent=1)
PY
$PY -I -u scripts/calibration_v12.py --manifest $P/ensemble_v12_2.json --cache data/bench/v12_12.9.1_ensemble/test_probs.npz --device mps > $LOG/calibration_12.9.1.log 2>&1; stamp "calibration exit $?"
[ -f $P/ensemble_v12_2.calibration.json ] || { stamp "HOLD: no calibration file"; exit 1; }
$PY -I scripts/promote_v12_2.py >> $LOG/v12_refresh.log 2>&1; stamp "promote exit $?"
rm -f $P/ensemble_v12_2.json $P/ensemble_v12_2.calibration.json
stamp PROMOTED
