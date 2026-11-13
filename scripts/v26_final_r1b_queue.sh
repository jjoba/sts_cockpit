#!/bin/bash
# 2026-11-09: finishes final-round phase 1 (see v26_final_r1_queue.sh for the runs). The first launch froze after 10 epochs: the three trainers had grown to 15 GB each on an 18 GB machine
# (small allocations grow about 50 MB a minute in the training loop, cause not found; the Metal queue then hung). Now each run resumes from its epoch 10 checkpoint and the process is restarted
# after every epoch so memory stays bounded; a chunk whose log is silent for 45 minutes is killed and retried (3 tries). Run from the project root.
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

chunk() { # name, epochs already saved, extra settings: trains one epoch in its own process, returns when its optimizer file is written
  n=$1; k=$2; shift 2
  for try in 1 2 3; do
    $PY -u scripts/train_model.py --set model_version=$n data_dir_name=$D dropout=0.1 lr_schedule=cosine lr_final_factor=0.01 batch_size=64 lr=0.03 prefetch_batches=8 'extra_features=["hp","gold","boss","asc"]' 'stages=["finetuning"]' 'epochs={"finetuning":20}' copy_flip_weight=1 "$DEAD" ema_decay=0.9999 resume_epoch=$k stop_epoch=$((k+1)) "$@" >> model_objects/dev_logs_$n.txt 2>&1 &
    pid=$!
    while kill -0 $pid 2>/dev/null; do
      sleep 60
      if [ $(( $(date +%s) - $(stat -f %m model_objects/dev_logs_$n.txt) )) -gt 2700 ]; then echo "QUEUE STALL $n epoch $k $(date +%H:%M), killing"; kill -9 $pid; fi
    done
    wait $pid
    [ -f model_objects/dev/$n/finetuning_epoch_${k}_opt.pt ] && [ -f model_objects/dev/$n/finetuning_epoch_${k}_ema.pth ] && return 0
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
train $A1 10 &
sleep 180
train $A2 10 hard_cap_all=true &
sleep 180
train $B2 10 optimizer=sgd momentum=0.9 lr=0.003 warmup_fraction=0.05 &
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
