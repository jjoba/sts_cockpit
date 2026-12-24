#!/bin/bash
# 2026-11-15: v27 control. The v26 final recipe (fnn_v26_final_ft: six-card hard cap, plain SGD, 4 x 929, batch 64, lr 0.03, dropout 0.1, copy flip 1, cosine) on the all floor data
# (data/training_data_v27, process_data.py ALL_FLOORS_A20=1) with epoch_floor_rate=0.25: every epoch trains on all lower ascension rows plus a fresh uniform 25 percent of the A20 floors
# (about L / 4 floors per run, equal weights). About 51 minutes per epoch on this machine (17.7M rows), one process per epoch with resume because the loop grows about 50 MB a minute.
#
#   start a run (10 epochs, one complete cosine cycle):     NAME=fnn_v27_ctrl_hp_gold_boss_asc_ep10 EP=10 scripts/v27_control_queue.sh
#   continue it later with MORE epochs (a warm restart: a new cosine cycle from the finished run's final weights, peak lr LR, default a third of the original):
#       NAME=fnn_v27_ctrl_hp_gold_boss_asc_ep10_plus10 EP=10 LR=0.01 INIT=model_objects/dev/fnn_v27_ctrl_hp_gold_boss_asc_ep10/finetuning_epoch_9.pth scripts/v27_control_queue.sh
#   an interrupted run restarts where it stopped: re-run the same command with START=<epochs already saved> (the epoch files are in model_objects/dev/<NAME>).
#   an interaction limited FM model (v27 candidate 1):  NAME=fnn_v27_fm_ep10 EP=10 LR=<lr> SET="architecture=fm fm_rank=32" scripts/v27_control_queue.sh
# Do not change EP for a run in progress, the cosine schedule is defined by it. Evaluate with scripts/v27_stress.py (V27_DATA=data/training_data_v27) and ui/server/build_metrics.py.
cd "$(dirname "$0")/.."
PY=${PY:-python3}
D=${D:-training_data_v27} # data folder under data/, training_data_v27b for the data with K=3 resampled lower ascension floors
NAME=${NAME:?set NAME}
EP=${EP:-10}
LR=${LR:-0.03}
START=${START:-0}
INIT=${INIT:-}
SET=${SET:-} # extra train_model.py settings, space separated, e.g. SET="architecture=fm fm_rank=32 optimizer=adam" (no spaces inside a value)
DEAD='hard_cap_cards=["corruption","barricade","masterreality","apotheosis","electrodynamics","establishment"]'

run() { # name, file that must exist when the epoch is done, extra settings: runs train_model.py with a silence watchdog and up to 3 tries
  n=$1; want=$2; shift 2
  for try in 1 2 3; do
    $PY -u scripts/train_model.py --set model_version=$n data_dir_name=$D dropout=0.1 batch_size=64 lr=$LR prefetch_batches=8 'extra_features=["hp","gold","boss","asc"]' copy_flip_weight=1 "$DEAD" baselines=false epoch_floor_rate=0.25 $SET "$@" >> model_objects/dev_logs_$n.txt 2>&1 &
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

echo "QUEUE START $NAME EP=$EP LR=$LR START=$START INIT=${INIT:-none} $(date +%H:%M)"
mkdir -p model_objects/dev/$NAME
init=""; [ -n "$INIT" ] && init="init_from=$INIT"
k=$START
while [ $k -lt $EP ]; do
  run $NAME model_objects/dev/$NAME/finetuning_epoch_${k}_opt.pt lr_schedule=cosine lr_final_factor=0.01 'stages=["finetuning"]' "epochs={\"finetuning\":$EP}" resume_epoch=$k stop_epoch=$((k+1)) $init || { echo "QUEUE FAILED $NAME epoch $k $(date +%H:%M)"; exit 1; }
  echo "QUEUE epoch $((k+1))/$EP done $(date +%H:%M)"
  k=$((k+1))
done
echo "QUEUE DONE $NAME $(date +%H:%M)"
