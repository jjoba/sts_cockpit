#!/bin/bash
# 2026-11-08: R1 to R3 of v26_b64_queue.sh continued for 10 more epochs (init_from the saved 10 epoch model, a second cosine cycle from lr 0.01 to 1%) to match the 20 epochs of the fast
# recipe baseline, then the standard evaluation of all five models. R3 is continued when its first 10 epochs are done. Run from the project root.
cd "$(dirname "$0")/.."
PY=python3
D=training_data_v26_asc
V=training_data_v26_asc_a20
LOG=model_objects/bench/v26_b64c
mkdir -p $LOG
BEST=fnn_v25_alpha_beta_mt_hp_gold_flip_synthetic
LAST=fnn_v26_ft_mt_hp_gold_boss_asc_a0_fixrecipe_every4_b256_ep20
P=fnn_v26_ft_mt_hp_gold_boss_asc_a0
R1=${P}_b64_ep10; R2=${P}_lowasc025_b64_ep10; R3=${P}_copyflip_b64_ep10
C1=${P}_b64_ep20c; C2=${P}_lowasc025_b64_ep20c; C3=${P}_copyflip_b64_ep20c
M=$BEST,$LAST,$C1,$C2,$C3

cont() { # source, new name, extra settings
  src=$1; n=$2; shift; shift
  $PY scripts/train_model.py --set model_version=$n init_from=model_objects/production/$src.pth data_dir_name=$D dropout=0.1 lr_schedule=cosine lr_final_factor=0.01 batch_size=64 lr=0.01 prefetch_batches=8 'extra_features=["hp","gold","boss","asc"]' 'stages=["finetuning"]' 'epochs={"finetuning":10}' "$@" > model_objects/dev_logs_$n.txt 2>&1 \
    && echo "QUEUE DONE $n $(date +%H:%M)" || echo "QUEUE FAILED $n $(date +%H:%M)"
}
echo "QUEUE START $(date +%H:%M)"
cont $R1 $C1 &
sleep 180
cont $R2 $C2 lower_asc_weight=0.25 &
# R3 still trains its first 10 epochs
until [ -f model_objects/production/$R3.pth ] && ! pgrep -f "model_version=$R3 data_dir" > /dev/null; do sleep 30; done
echo "R3 first 10 epochs done $(date +%H:%M)"
cont $R3 $C3 copy_flip_weight=1 &
wait
echo "QUEUE EVAL $(date +%H:%M)"
$PY scripts/eval_models.py $V $LOG/rescore.csv ${M//,/ } > $LOG/rescore.log 2>&1 || echo "QUEUE FAILED rescore"
DECISIONS_TAG=v26 $PY scripts/interaction_bench.py models=$M name=v26_b64c data=$V sections=combos,upgrades,picks,agreement > $LOG/bench.log 2>&1 || echo "QUEUE FAILED interaction_bench"
for n in ${M//,/ }; do
  mkdir -p $LOG/dup_$n
  MODEL=$n DATA=$V $PY scripts/duplicate_effects.py $LOG/dup_$n > $LOG/dup_$n/out.txt 2>&1 || echo "QUEUE FAILED duplicate_effects $n"
done
DECISIONS_TAG=v26 $PY scripts/head_effects.py models=$M name=v26_b64c_heads data=$V > $LOG/heads.log 2>&1 || echo "QUEUE FAILED head_effects"
$PY scripts/relic_calibration.py models=$M name=v26_b64c_relics data=$V > $LOG/relics.log 2>&1 || echo "QUEUE FAILED relic_calibration"
$PY scripts/ascension_check.py models=$C1,$C2,$C3,$LAST name=v26_b64c_ascension data=$V > $LOG/ascension.log 2>&1 || echo "QUEUE FAILED ascension_check"
echo "QUEUE ALL DONE $(date +%H:%M)"
