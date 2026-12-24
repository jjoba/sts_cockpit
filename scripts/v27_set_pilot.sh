#!/bin/bash
# Set Transformer / Deep Set pilot on the v27b data: 3 epochs x 1.5M rows each (cosine over the 3), no flip penalty pass, not logged or sent to production.
# Compare ft_log_loss per epoch in model_objects/dev/set_pilot_*/metrics.csv (the FM pilot: adam 0.003 -> ll .1312, AUC .894).   usage: scripts/v27_set_pilot.sh
cd "$(dirname "$0")/.."
PY=${PY:-python3}
CFGS=("${@:-2 0.001}")
for cfg in "${CFGS[@]}"; do
  set -- $cfg; n=set_pilot_L$1_$2
  $PY -u scripts/train_model.py --set model_version=$n data_dir_name=training_data_v27b batch_size=64 dropout=0 prefetch_batches=8 'extra_features=["hp","gold","boss","asc"]' \
    'hard_cap_cards=["corruption","barricade","masterreality","apotheosis","electrodynamics","establishment"]' baselines=false epoch_floor_rate=0.25 architecture=set set_layers=$1 \
    optimizer=adam lr=$2 lr_schedule=cosine lr_final_factor=0.01 'stages=["finetuning"]' 'epochs={"finetuning":3}' max_train_rows=1500000 log_experiment=false save_production=false > model_objects/dev_logs_$n.txt 2>&1
  echo "PILOT $n done $(date +%H:%M)"
done
