#!/bin/bash
# 2026-11-09: memory growth bisect after the round-1 hang (three 15 GB processes on an 18 GB machine). Round 1 recipe without weight averaging, 3,000,000 rows, one change per run. Run from the project root.
cd "$(dirname "$0")/.."
run() { # name, extra settings
  n=$1; shift
  python3 -u scripts/train_model.py --set model_version=$n data_dir_name=training_data_v26_asc dropout=0.1 lr_schedule=cosine lr_final_factor=0.01 batch_size=64 lr=0.03 prefetch_batches=8 'extra_features=["hp","gold","boss","asc"]' 'stages=["finetuning"]' 'epochs={"finetuning":1}' max_train_rows=3000000 ft_eval_rows=200000 baselines=false save_production=false log_experiment=false copy_flip_weight=1 'hard_cap_cards=["corruption","barricade","masterreality","apotheosis","electrodynamics","establishment"]' "$@" > model_objects/bench/v26_final/$n.log 2>&1
}
run smoke_mem_base &
run smoke_mem_flush mps_flush_every=500 &
run smoke_mem_flush50 mps_flush_every=50 &
wait
