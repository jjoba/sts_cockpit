#!/bin/bash
# 2026-11-07: item 18 with the v25 recipe (dropout 0.1, cosine to lr_final_factor 0.01): finetuning on every ascension (A0 to A20) with the ascension input AND the boss input,
# 20 epochs, then the standard evaluation against the best v25 and the corrected A20 only control and boss models on the same A20 contexts. Run from the project root.
cd "$(dirname "$0")/.."
PY=python3
D=training_data_v26_asc
V=training_data_v26_asc_a20
LOG=model_objects/bench/v26_asc
NAME=fnn_v26_ft_mt_hp_gold_boss_asc_a0_fixrecipe_every4_b256_ep20
BEST=fnn_v25_alpha_beta_mt_hp_gold_flip_synthetic
CTRL=fnn_v26_ft_mt_hp_gold_fixrecipe_every4_b256_ep40
BOSS=fnn_v26_ft_mt_hp_gold_boss_fixrecipe_every4_b256_ep40
M=$BEST,$CTRL,$BOSS,$NAME

echo "QUEUE START $NAME $(date +%H:%M)"
if $PY scripts/train_model.py --set model_version=$NAME data_dir_name=$D dropout=0.1 lr_schedule=cosine lr_final_factor=0.01 batch_size=256 lr=0.12 upgrade_flip_every=4 'extra_features=["hp","gold","boss","asc"]' 'stages=["finetuning"]' 'epochs={"finetuning":20}' > model_objects/dev_logs_$NAME.txt 2>&1; then
  echo "QUEUE DONE $NAME $(date +%H:%M)"
else
  echo "QUEUE FAILED $NAME $(date +%H:%M)"; exit 1
fi
echo "QUEUE EVAL $(date +%H:%M)"
$PY scripts/eval_models.py $V $LOG/asc_fix_rescore.csv ${M//,/ } > $LOG/asc_fix_rescore.log 2>&1 || echo "QUEUE FAILED rescore"
DECISIONS_TAG=v26 $PY scripts/interaction_bench.py models=$M name=v26_asc_fix data=$V sections=combos,upgrades,picks,agreement > $LOG/asc_fix_bench.log 2>&1 || echo "QUEUE FAILED interaction_bench"
DECISIONS_TAG=v26 $PY scripts/head_effects.py models=$M name=v26_asc_fix_heads data=$V > $LOG/asc_fix_heads.log 2>&1 || echo "QUEUE FAILED head_effects"
$PY scripts/relic_calibration.py models=$M name=v26_asc_fix_relics data=$V > $LOG/asc_fix_relics.log 2>&1 || echo "QUEUE FAILED relic_calibration"
$PY scripts/ascension_check.py models=$NAME,$BOSS name=v26_asc_fix_ascension data=$V > $LOG/asc_fix_ascension.log 2>&1 || echo "QUEUE FAILED ascension_check"
echo "QUEUE ALL DONE $(date +%H:%M)"
