#!/bin/bash
# 2026-11-13: Gate 2 evaluation of the three final runs against the earlier models. Run from the project root after the queue prints QUEUE ALL DONE (or with the models that finished).
# Usage: scripts/v26_final_r3_eval.sh [model names of the finished final runs, default F1 F2 F3]
cd "$(dirname "$0")/.."
PY=python3
V=training_data_v26_asc_a20
LOG=model_objects/bench/v26_final_r3
mkdir -p $LOG
BEST=fnn_v25_alpha_beta_mt_hp_gold_flip_synthetic
C3=fnn_v26_ft_mt_hp_gold_boss_asc_a0_copyflip_b64_ep20c
A1=fnn_v26_ft_mt_hp_gold_boss_asc_a0_hc6_b64_ep20
FINAL=${@:-fnn_v26_final_pre2 fnn_v26_final_ft fnn_v26_final_pre4}
M=$BEST,$C3,$A1,$(echo $FINAL | tr ' ' ',')
echo "EVAL START $(date +%H:%M) $M"
$PY scripts/eval_models.py $V $LOG/rescore.csv ${M//,/ } > $LOG/rescore.log 2>&1 || echo "EVAL FAILED rescore"
DECISIONS_TAG=v26 $PY scripts/interaction_bench.py models=$M name=v26_final_r3 data=$V sections=combos,upgrades,picks,agreement > $LOG/bench.log 2>&1 || echo "EVAL FAILED interaction_bench"
for n in $FINAL; do
  mkdir -p $LOG/dup_$n
  MODEL=$n DATA=$V $PY scripts/duplicate_effects.py $LOG/dup_$n > $LOG/dup_$n/out.txt 2>&1 || echo "EVAL FAILED duplicate_effects $n"
done
DECISIONS_TAG=v26 $PY scripts/head_effects.py models=$M name=v26_final_r3_heads data=$V > $LOG/heads.log 2>&1 || echo "EVAL FAILED head_effects"
$PY scripts/relic_calibration.py models=$M name=v26_final_r3_relics data=$V > $LOG/relics.log 2>&1 || echo "EVAL FAILED relic_calibration"
$PY scripts/ascension_check.py models=$A1,$(echo $FINAL | tr ' ' ',') name=v26_final_r3_ascension data=$V > $LOG/ascension.log 2>&1 || echo "EVAL FAILED ascension_check"
echo "EVAL DONE $(date +%H:%M)"
