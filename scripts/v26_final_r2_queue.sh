#!/bin/bash
# 2026-11-10: final-round phase 1b. Gate 1 chose A1 (six-card hard cap, plain SGD, no weight averaging) as the base recipe; these two runs change only the size of the network:
#   W15 = hidden width 1.5x (1394 instead of 929)   D6 = 6 hidden layers instead of 4
# One process per epoch (the training loop grows about 50 MB a minute), a silent chunk is killed and retried, as in v26_final_r1b_queue.sh. Run from the project root.
cd "$(dirname "$0")/.."
PY=python3
D=training_data_v26_asc
V=training_data_v26_asc_a20
LOG=model_objects/bench/v26_final_r2
mkdir -p $LOG
BEST=fnn_v25_alpha_beta_mt_hp_gold_flip_synthetic
C3=fnn_v26_ft_mt_hp_gold_boss_asc_a0_copyflip_b64_ep20c
P=fnn_v26_ft_mt_hp_gold_boss_asc_a0
A1=${P}_hc6_b64_ep20; W15=${P}_hc6_w1394_b64_ep20; D6=${P}_hc6_d6_b64_ep20
DEAD='hard_cap_cards=["corruption","barricade","masterreality","apotheosis","electrodynamics","establishment"]'

chunk() { # name, epochs already saved, extra settings: trains one epoch in its own process, returns when its optimizer file is written
  n=$1; k=$2; shift 2
  for try in 1 2 3; do
    $PY -u scripts/train_model.py --set model_version=$n data_dir_name=$D dropout=0.1 lr_schedule=cosine lr_final_factor=0.01 batch_size=64 lr=0.03 prefetch_batches=8 'extra_features=["hp","gold","boss","asc"]' 'stages=["finetuning"]' 'epochs={"finetuning":20}' copy_flip_weight=1 "$DEAD" resume_epoch=$k stop_epoch=$((k+1)) "$@" >> model_objects/dev_logs_$n.txt 2>&1 &
    pid=$!
    while kill -0 $pid 2>/dev/null; do
      sleep 60
      if [ $(( $(date +%s) - $(stat -f %m model_objects/dev_logs_$n.txt) )) -gt 2700 ]; then echo "QUEUE STALL $n epoch $k $(date +%H:%M), killing"; kill -9 $pid; fi
    done
    wait $pid
    [ -f model_objects/dev/$n/finetuning_epoch_${k}_opt.pt ] && return 0
    echo "QUEUE RETRY $n epoch $k try $try $(date +%H:%M)"
  done
  return 1
}

train() { # name, epochs already saved, extra settings
  n=$1; k=$2; shift 2
  while [ $k -lt 20 ]; do
    chunk $n $k "$@" || { echo "QUEUE FAILED $n epoch $k $(date +%H:%M)"; return 1; }
    k=$((k+1))
  done
  echo "QUEUE DONE $n $(date +%H:%M)"
}
echo "QUEUE START $(date +%H:%M)"
train $W15 0 hidden_width=1394 &
sleep 180
train $D6 0 n_hidden=6 &
wait
echo "QUEUE EVAL $(date +%H:%M)"
M=$BEST,$C3,$A1,$W15,$D6
$PY scripts/eval_models.py $V $LOG/rescore.csv ${M//,/ } > $LOG/rescore.log 2>&1 || echo "QUEUE FAILED rescore"
DECISIONS_TAG=v26 $PY scripts/interaction_bench.py models=$M name=v26_final_r2 data=$V sections=combos,upgrades,picks,agreement > $LOG/bench.log 2>&1 || echo "QUEUE FAILED interaction_bench"
for n in $W15 $D6; do
  mkdir -p $LOG/dup_$n
  MODEL=$n DATA=$V $PY scripts/duplicate_effects.py $LOG/dup_$n > $LOG/dup_$n/out.txt 2>&1 || echo "QUEUE FAILED duplicate_effects $n"
done
DECISIONS_TAG=v26 $PY scripts/head_effects.py models=$M name=v26_final_r2_heads data=$V > $LOG/heads.log 2>&1 || echo "QUEUE FAILED head_effects"
$PY scripts/relic_calibration.py models=$M name=v26_final_r2_relics data=$V > $LOG/relics.log 2>&1 || echo "QUEUE FAILED relic_calibration"
$PY scripts/ascension_check.py models=$A1,$W15,$D6 name=v26_final_r2_ascension data=$V > $LOG/ascension.log 2>&1 || echo "QUEUE FAILED ascension_check"
echo "QUEUE ALL DONE $(date +%H:%M)"
