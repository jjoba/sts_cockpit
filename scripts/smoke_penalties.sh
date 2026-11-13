#!/bin/bash
# 2026-11-08: one-change smoke runs (640,000 rows from the C3 model) to find which new setting degraded the first smoke run. Run from the project root.
cd "$(dirname "$0")/.."
run() { # name, extra settings
  n=$1; shift
  python3 -u scripts/train_model.py --set model_version=$n init_from=model_objects/production/fnn_v26_ft_mt_hp_gold_boss_asc_a0_copyflip_b64_ep20c.pth data_dir_name=training_data_v26_asc dropout=0.1 lr_schedule=cosine lr_final_factor=0.01 batch_size=64 lr=0.003 prefetch_batches=8 'extra_features=["hp","gold","boss","asc"]' 'stages=["finetuning"]' 'epochs={"finetuning":1}' max_train_rows=640000 ft_eval_rows=200000 baselines=false save_production=false log_experiment=false copy_flip_weight=1 "$@" > model_objects/bench/v26_final/$n.log 2>&1
}
DEAD='hard_cap_cards=["corruption","barricade","masterreality","apotheosis","electrodynamics","establishment"]'
run smoke_v4 "$DEAD" &
sleep 30
run smoke_v5 "$DEAD" hard_cap_all=true &
wait
