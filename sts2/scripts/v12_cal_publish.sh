#!/bin/bash
# 2026-12-08: waits for calibration_v12.py (started before the promotion, writes production/ensemble_v12.calibration.json), then publishes it as the production calibration (ensemble.calibration.json),
# records it in the manifest and the catalog, and restarts nothing (the UI reloads an engine when the calibration file changes).
cd "$(dirname "$0")/.."
PY=../sts_cockpit_venv/bin/python
while pgrep -f "scripts/calibration_v12.py" > /dev/null; do sleep 60; done
if [ -f model_objects/production/ensemble_v12.calibration.json ]; then
  cp model_objects/production/ensemble_v12.calibration.json model_objects/production/ensemble.calibration.json
  $PY -I - <<'PYEOF'
import json
p = "model_objects/production/ensemble.json"; m = json.load(open(p)); m["calibration"] = "ensemble.calibration.json"; json.dump(m, open(p, "w"), indent=1)
PYEOF
  echo "V12 calibration published $(date)"
else
  echo "calibration did not produce a file $(date)"
fi
