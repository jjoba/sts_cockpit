#!/bin/bash
# 2026-11-08: the best v25 recipe (batch 64, lr 0.03, flip penalty on every step, dropout 0.1, cosine) as finetune only on the A0 to A20 data with hp, gold, boss and ascension
# inputs (R1), and the same with the two ideas to compare against it, all three at once (a measured 22k rows/s in total against 11k for one job, see below):
#   R1 base   R2 lower_asc_weight=0.25 (rows below A20 count a quarter in the loss)   R3 copy_flip_weight=1 (item 21 option A, diminishing returns for duplicate copies)
# 10 epochs each (the 2026-11-07 run with the fast recipe had 20), prefetch_batches=8 (bit identical results, 1.7x faster than 0 on this machine). Run from the project root.
cd "$(dirname "$0")/.."
PY=python3
D=training_data_v26_asc
V=training_data_v26_asc_a20
LOG=model_objects/bench/v26_b64
mkdir -p $LOG
BEST=fnn_v25_alpha_beta_mt_hp_gold_flip_synthetic
LAST=fnn_v26_ft_mt_hp_gold_boss_asc_a0_fixrecipe_every4_b256_ep20
R1=fnn_v26_ft_mt_hp_gold_boss_asc_a0_b64_ep10
R2=fnn_v26_ft_mt_hp_gold_boss_asc_a0_lowasc025_b64_ep10
R3=fnn_v26_ft_mt_hp_gold_boss_asc_a0_copyflip_b64_ep10
M=$BEST,$LAST,$R1,$R2,$R3

train() { # name, extra settings
  n=$1; shift
  $PY scripts/train_model.py --set model_version=$n data_dir_name=$D dropout=0.1 lr_schedule=cosine lr_final_factor=0.01 batch_size=64 lr=0.03 prefetch_batches=8 'extra_features=["hp","gold","boss","asc"]' 'stages=["finetuning"]' 'epochs={"finetuning":10}' "$@" > model_objects/dev_logs_$n.txt 2>&1 \
    && echo "QUEUE DONE $n $(date +%H:%M)" || echo "QUEUE FAILED $n $(date +%H:%M)"
}
echo "QUEUE START $(date +%H:%M)"
train $R1 &
sleep 180
train $R2 lower_asc_weight=0.25 &
sleep 180
train $R3 copy_flip_weight=1 &
wait
echo "QUEUE EVAL $(date +%H:%M)"
$PY scripts/eval_models.py $V $LOG/rescore.csv ${M//,/ } > $LOG/rescore.log 2>&1 || echo "QUEUE FAILED rescore"
DECISIONS_TAG=v26 $PY scripts/interaction_bench.py models=$M name=v26_b64 data=$V sections=combos,upgrades,picks,agreement > $LOG/bench.log 2>&1 || echo "QUEUE FAILED interaction_bench"
for n in ${M//,/ }; do
  mkdir -p $LOG/dup_$n
  MODEL=$n DATA=$V $PY scripts/duplicate_effects.py $LOG/dup_$n > $LOG/dup_$n/out.txt 2>&1 || echo "QUEUE FAILED duplicate_effects $n"
done
DECISIONS_TAG=v26 $PY scripts/head_effects.py models=$M name=v26_b64_heads data=$V > $LOG/heads.log 2>&1 || echo "QUEUE FAILED head_effects"
$PY scripts/relic_calibration.py models=$M name=v26_b64_relics data=$V > $LOG/relics.log 2>&1 || echo "QUEUE FAILED relic_calibration"
$PY scripts/ascension_check.py models=$R1,$R2,$R3,$LAST name=v26_b64_ascension data=$V > $LOG/ascension.log 2>&1 || echo "QUEUE FAILED ascension_check"
echo "QUEUE ALL DONE $(date +%H:%M)"
