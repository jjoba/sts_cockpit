#!/bin/bash
# 2026-12-08 architecture variant 12.2.0.0: 12.0.0.0 recipe (seed 0, 10 epochs) with a SwiGLU feed-forward layer and a LayerNorm before the readout MLP (outstanding_experiments.md). Adopt only if it beats 12.0.0.0 (val 0.5144) by more than ~0.0005.
cd "$(dirname "$0")/.."
PY=../sts_cockpit_venv/bin/python; LOG=data/pipeline/logs; R=runs
stamp() { echo "V12CHAIN3 $* $(date '+%m-%d %H:%M')"; }
caffeinate -i -w $$ &
N=set_V12_d128L4swigluRln_surv_ep10_s0_1208; tries=0
while [ ! -f model_objects/$R/$N.pt ]; do
  tries=$((tries + 1)); [ $tries -gt 16 ] && { stamp "GAVE UP $N"; break; }
  $PY -I -u scripts/train_v12.py --save-as $R/$N --device mps --seed 0 --ffn swiglu --read-ln --resume --stop-epoch 2 >> $LOG/v12_train_$N.log 2>&1
  stamp "$N attempt $tries exit $?"
done
stamp "trained $N: $(grep 'best epoch' $LOG/v12_train_$N.log | tail -1 | cut -c1-140)"
$PY -I -u scripts/registry.py fit 12.2.0 > $LOG/registry_fit_12.2.0.log 2>&1; stamp "registry fit exit $?"
stamp DONE
