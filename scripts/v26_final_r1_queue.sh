#!/bin/bash
# 2026-11-08: final-round phase 1 (outstanding_experiments.md, hard caps on duplicate copies). Three finetune-only runs from scratch, 20 epochs, one cosine cycle, batch 64, all on
# the C3 recipe (copy flip penalty weight 1, boss and ascension inputs, A0-A20 data) with the six cards whose second copy does nothing hard capped inside the network:
#   A1 = baseline (hard_cap_cards only)
#   A2 = A1 + hard_cap_all (every card of copy_caps.json capped at the copies its training data supports)
#   B2 = A1 with SGD momentum 0.9 (lr 0.003, the same step size as plain SGD at 0.03) and 5% warmup
# Weight averaging (ema_decay 0.9999, about 10,000 steps) is evaluated next to the raw model in every run, the last epoch of each is scored as <name>_ema.
# Then the standard evaluation against C3 and the best v25. Run from the project root.
cd "$(dirname "$0")/.."
PY=python3
D=training_data_v26_asc
V=training_data_v26_asc_a20
LOG=model_objects/bench/v26_final_r1
mkdir -p $LOG
BEST=fnn_v25_alpha_beta_mt_hp_gold_flip_synthetic
C3=fnn_v26_ft_mt_hp_gold_boss_asc_a0_copyflip_b64_ep20c
P=fnn_v26_ft_mt_hp_gold_boss_asc_a0
A1=${P}_hc6_b64_ep20; A2=${P}_hcall_b64_ep20; B2=${P}_mom_hc6_b64_ep20
DEAD='hard_cap_cards=["corruption","barricade","masterreality","apotheosis","electrodynamics","establishment"]'

train() { # name, extra settings
  n=$1; shift
  $PY -u scripts/train_model.py --set model_version=$n data_dir_name=$D dropout=0.1 lr_schedule=cosine lr_final_factor=0.01 batch_size=64 lr=0.03 prefetch_batches=8 'extra_features=["hp","gold","boss","asc"]' 'stages=["finetuning"]' 'epochs={"finetuning":20}' copy_flip_weight=1 "$DEAD" ema_decay=0.9999 "$@" > model_objects/dev_logs_$n.txt 2>&1 \
    && echo "QUEUE DONE $n $(date +%H:%M)" || echo "QUEUE FAILED $n $(date +%H:%M)"
}
echo "QUEUE START $(date +%H:%M)"
train $A1 &
sleep 180
train $A2 hard_cap_all=true &
sleep 180
train $B2 optimizer=sgd momentum=0.9 lr=0.003 warmup_fraction=0.05 &
wait
echo "QUEUE EVAL $(date +%H:%M)"
M=$BEST,$C3
for n in $A1 $A2 $B2; do
  # last epoch's weight average becomes a model of its own (config copied so the scoring scripts know its inputs)
  mkdir -p model_objects/dev/${n}_ema
  cp model_objects/dev/$n/config.json model_objects/dev/${n}_ema/config.json
  cp model_objects/dev/$n/finetuning_epoch_19_ema.pth model_objects/production/${n}_ema.pth
  M=$M,$n,${n}_ema
done
$PY scripts/eval_models.py $V $LOG/rescore.csv ${M//,/ } > $LOG/rescore.log 2>&1 || echo "QUEUE FAILED rescore"
DECISIONS_TAG=v26 $PY scripts/interaction_bench.py models=$M name=v26_final_r1 data=$V sections=combos,upgrades,picks,agreement > $LOG/bench.log 2>&1 || echo "QUEUE FAILED interaction_bench"
for n in ${M//,/ }; do
  mkdir -p $LOG/dup_$n
  MODEL=$n DATA=$V $PY scripts/duplicate_effects.py $LOG/dup_$n > $LOG/dup_$n/out.txt 2>&1 || echo "QUEUE FAILED duplicate_effects $n"
done
DECISIONS_TAG=v26 $PY scripts/head_effects.py models=$M name=v26_final_r1_heads data=$V > $LOG/heads.log 2>&1 || echo "QUEUE FAILED head_effects"
$PY scripts/relic_calibration.py models=$M name=v26_final_r1_relics data=$V > $LOG/relics.log 2>&1 || echo "QUEUE FAILED relic_calibration"
$PY scripts/ascension_check.py models=$A1,$A2,$B2,$C3 name=v26_final_r1_ascension data=$V > $LOG/ascension.log 2>&1 || echo "QUEUE FAILED ascension_check"
echo "QUEUE ALL DONE $(date +%H:%M)"
