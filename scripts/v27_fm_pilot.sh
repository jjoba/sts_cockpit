#!/bin/bash
# FM learning rate pilot: 3 epochs x 1.5M rows each (cosine over the 3), no flip penalty (skips its 5 minute statistics pass), not logged or sent to production.
# Compare the per epoch ft_log_loss in model_objects/dev/fm_pilot_*/metrics.csv.   usage: scripts/v27_fm_pilot.sh
cd "$(dirname "$0")/.."
PY=${PY:-sts_cockpit_venv/bin/python}
for cfg in "sgd 0.03" "sgd 0.3" "adam 0.003" "adam 0.0003"; do
  set -- $cfg; n=fm_pilot_$1_$2
  $PY -u scripts/train_model.py --set model_version=$n data_dir_name=training_data_v27 batch_size=64 dropout=0 prefetch_batches=8 'extra_features=["hp","gold","boss","asc"]' \
    'hard_cap_cards=["corruption","barricade","masterreality","apotheosis","electrodynamics","establishment"]' baselines=false epoch_floor_rate=0.25 architecture=fm fm_rank=32 \
    optimizer=$1 lr=$2 lr_schedule=cosine lr_final_factor=0.01 'stages=["finetuning"]' 'epochs={"finetuning":3}' max_train_rows=1500000 log_experiment=false save_production=false > model_objects/dev_logs_$n.txt 2>&1
  echo "PILOT $n done $(date +%H:%M)"
done
