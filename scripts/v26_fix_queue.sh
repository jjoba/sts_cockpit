#!/bin/bash
# 2026-11-07: the v26 runs so far (control, boss, A0 with ascension) were trained with the DEFAULT dropout 0.5 and constant learning rate, not the v24 / v25 recipe
# (dropout 0.1, cosine schedule to lr_final_factor 0.01), which is why they fit worse than v25 on the same data. This reruns the matched control / boss pair with the
# v25 recipe on training_data_v26, after the A0 model that is already training has finished, and scores the best v25 (fnn_v25_alpha_beta_mt_hp_gold_flip_synthetic)
# on the same test set. Run from the project root.
cd "$(dirname "$0")/.."
PY=python3
LOG=model_objects/bench/v26_asc
FIX="data_dir_name=training_data_v26 dropout=0.1 lr_schedule=cosine lr_final_factor=0.01 batch_size=256 lr=0.12 upgrade_flip_every=4"
train() { # name, extra args
  name=$1; shift
  echo "QUEUE START $name $(date +%H:%M)"
  if $PY scripts/train_model.py --set model_version=$name $FIX 'stages=["finetuning"]' 'epochs={"finetuning":40}' "$@" > model_objects/dev_logs_$name.txt 2>&1; then
    echo "QUEUE DONE $name $(date +%H:%M)"
  else
    echo "QUEUE FAILED $name $(date +%H:%M)"
  fi
}
train fnn_v26_ft_mt_hp_gold_fixrecipe_every4_b256_ep40 'extra_features=["hp","gold"]'
train fnn_v26_ft_mt_hp_gold_boss_fixrecipe_every4_b256_ep40 'extra_features=["hp","gold","boss"]'
$PY scripts/eval_models.py training_data_v26 $LOG/v25best_on_v26.csv fnn_v25_alpha_beta_mt_hp_gold_flip_synthetic fnn_v26_ft_mt_hp_gold_fixrecipe_every4_b256_ep40 fnn_v26_ft_mt_hp_gold_boss_fixrecipe_every4_b256_ep40 > $LOG/v25best_on_v26.log 2>&1 && echo "QUEUE DONE rescore" || echo "QUEUE FAILED rescore"

# Card and relic interactions on equal footing: best v25, corrected control, corrected boss (A20 only view of the all ascension data, v26 decision arrays)
V=training_data_v26_asc_a20
M=fnn_v25_alpha_beta_mt_hp_gold_flip_synthetic,fnn_v26_ft_mt_hp_gold_fixrecipe_every4_b256_ep40,fnn_v26_ft_mt_hp_gold_boss_fixrecipe_every4_b256_ep40
echo "QUEUE EVAL $(date +%H:%M)"
DECISIONS_TAG=v26 $PY scripts/interaction_bench.py models=$M name=v26_fix data=$V sections=combos,upgrades,picks,agreement > $LOG/fix_bench.log 2>&1 || echo "QUEUE FAILED interaction_bench"
DECISIONS_TAG=v26 $PY scripts/head_effects.py models=$M name=v26_fix_heads data=$V > $LOG/fix_heads.log 2>&1 || echo "QUEUE FAILED head_effects"
$PY scripts/relic_calibration.py models=$M name=v26_fix_relics data=$V > $LOG/fix_relics.log 2>&1 || echo "QUEUE FAILED relic_calibration"
echo "QUEUE ALL DONE $(date +%H:%M)"
