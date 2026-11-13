#!/bin/bash
# 2026-11-11: final round, phase 2. Final recipe = A1 (six-card hard cap, plain SGD, no averaging, 4 x 929), a true 40-epoch cosine finetune, three variants:
#   F2 = finetune only        F1 = 2 epochs of pretraining on the alpha sample, then finetune        F3 = 4 epochs of pretraining (continues F1's chain), then finetune
# Pretraining runs one process per epoch (each starts from the previous epoch's weights, constant lr as in the earlier pretraining recipe, a new seed per epoch) because the loop
# grows about 50 MB a minute; finetuning is one process per epoch with resume as in v26_final_r2_queue.sh. The baselines step (12 GB peak) is skipped by reusing A1's baselines.json.
# Evaluation is separate: scripts/v26_final_r3_eval.sh. Run from the project root.
cd "$(dirname "$0")/.."
PY=python3
D=training_data_v26_asc_final
EP=40
DEAD='hard_cap_cards=["corruption","barricade","masterreality","apotheosis","electrodynamics","establishment"]'
A1DIR=model_objects/dev/fnn_v26_ft_mt_hp_gold_boss_asc_a0_hc6_b64_ep20
F1=fnn_v26_final_pre2; F2=fnn_v26_final_ft; F3=fnn_v26_final_pre4

run() { # name, log, retries until a file exists: runs train_model.py in the background with a silence watchdog
  n=$1; want=$2; shift 2
  for try in 1 2 3; do
    $PY -u scripts/train_model.py --set model_version=$n data_dir_name=$D dropout=0.1 batch_size=64 lr=0.03 prefetch_batches=8 'extra_features=["hp","gold","boss","asc"]' copy_flip_weight=1 "$DEAD" reuse_baselines=true "$@" >> model_objects/dev_logs_$n.txt 2>&1 &
    pid=$!
    while kill -0 $pid 2>/dev/null; do
      sleep 60
      if [ $(( $(date +%s) - $(stat -f %m model_objects/dev_logs_$n.txt) )) -gt 2700 ]; then echo "QUEUE STALL $n $(date +%H:%M), killing"; kill -9 $pid; fi
    done
    wait $pid
    [ -f $want ] && return 0
    echo "QUEUE RETRY $n try $try $(date +%H:%M)"
  done
  return 1
}

prep() { mkdir -p model_objects/dev/$1; cp $A1DIR/baselines.json model_objects/dev/$1/baselines.json; }

pretrain() { # chain name, target epochs: epoch i comes from model_objects/dev/<chain>_pre<i>/pre_training_alpha_epoch_0.pth
  c=$1; upto=$2
  for i in $(seq 1 $upto); do
    [ -f model_objects/dev/${c}_pre$i/pre_training_alpha_epoch_0.pth ] && continue
    init=""; [ $i -gt 1 ] && init="init_from=model_objects/dev/${c}_pre$((i-1))/pre_training_alpha_epoch_0.pth"
    prep ${c}_pre$i
    run ${c}_pre$i model_objects/dev/${c}_pre$i/pre_training_alpha_epoch_0.pth lr_schedule=constant seed=$i 'stages=["pre_training_alpha"]' 'epochs={"pre_training_alpha":1}' save_production=false $init || { echo "QUEUE FAILED pretrain $c $i"; return 1; }
    echo "QUEUE pretrain epoch $i done $(date +%H:%M)"
  done
}

finetune() { # name, init file or "", extra settings
  n=$1; init=$2; shift 2
  [ -n "$init" ] && init="init_from=$init"
  prep $n
  k=0
  while [ $k -lt $EP ]; do
    run $n model_objects/dev/$n/finetuning_epoch_${k}_opt.pt lr_schedule=cosine lr_final_factor=0.01 'stages=["finetuning"]' "epochs={\"finetuning\":$EP}" resume_epoch=$k stop_epoch=$((k+1)) $init "$@" || { echo "QUEUE FAILED $n epoch $k $(date +%H:%M)"; return 1; }
    k=$((k+1))
  done
  echo "QUEUE DONE $n $(date +%H:%M)"
}

echo "QUEUE START $(date +%H:%M)"
finetune $F2 "" &
sleep 240
( pretrain chain 2 && { finetune $F1 model_objects/dev/chain_pre2/pre_training_alpha_epoch_0.pth & }
  pretrain chain 4 && { finetune $F3 model_objects/dev/chain_pre4/pre_training_alpha_epoch_0.pth & }
  wait ) &
wait
echo "QUEUE ALL DONE $(date +%H:%M)"
