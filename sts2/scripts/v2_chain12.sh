#!/bin/bash
# 2026-11-28: after chain 11 has trained seeds 1 and 2 of V9: the ensemble metrics (ensemble_eval.py: lift over a single model) and the agreement / decision analysis (ensemble_agreement.py),
# and the UI-decision analysis (ensemble_ui_decisions.py: what the ensemble changes for a player of the UI), the three V9 seeds as members, the V8 production model alongside. Waits for the seed 2 file, so it can be started at any time. Nothing is promoted.
cd "$(dirname "$0")/.."
PY=../sts_cockpit_venv/bin/python; LOG=data/pipeline/logs; R=runs
stamp() { echo "V2CHAIN12 $* $(date '+%m-%d %H:%M')"; }
M=$R/set_V9_d128L4attn_surv_s0_1128,$R/set_V9_d128L4attn_surv_s1_1128,$R/set_V9_d128L4attn_surv_s2_1128
while [ ! -f model_objects/$R/set_V9_d128L4attn_surv_s2_1128.pt ] || pgrep -f v2_chain11.sh > /dev/null; do sleep 60; done
$PY -I scripts/ensemble_eval.py --members $M --others production/current --name v9_ensemble --device mps > $LOG/v2_ensemble_eval.log 2>&1 && stamp "ensemble_eval done" || stamp "ensemble_eval FAILED"
$PY -I scripts/ensemble_agreement.py --members $M --others production/current --name v9_ensemble --device mps > $LOG/v2_ensemble_agreement.log 2>&1 && stamp "ensemble_agreement done" || stamp "ensemble_agreement FAILED"
$PY -I scripts/ensemble_ui_decisions.py --members $M --others production/current --name v9_ensemble > $LOG/v2_ensemble_ui.log 2>&1 && stamp "ensemble_ui_decisions done" || stamp "ensemble_ui_decisions FAILED"
stamp DONE
