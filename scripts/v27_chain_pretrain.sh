#!/bin/bash
# 2026-11-24. After the 40 epoch set transformer run: (0) evaluate it, (1) 4 alpha pretraining epochs (each one process, init from the previous epoch, Adam lr 0.001 constant,
# a fresh random 14.4M row sample of the alpha data per epoch = the size of a finetuning epoch), (2) 10 finetuning epochs from the last alpha weights (cosine, lr 0.001, v27b data),
# (3) evaluate it. Set model: 2 layers, set_size. Alpha data: data/training_data_v27b/pre_training_alpha (symlink to training_data_v27b_alpha, built by v27b_alpha_build.sh).
#   usage: nohup scripts/v27_chain_pretrain.sh > /tmp/pre_chain.out 2>&1 &
cd "$(dirname "$0")/.."
R=$PWD; PY=${PY:-python3}
ST40=fnn_v27b_st_hp_gold_boss_asc_ep40; ST10=fnn_v27b_st_hp_gold_boss_asc_ep10; DS=fnn_v27b_ds_hp_gold_boss_asc_ep10
NAME=fnn_v27b_stpre4_hp_gold_boss_asc_ep10; AL=fnn_v27b_stpre4_alpha
ARCH="architecture=set set_layers=2 set_size=true optimizer=adam"
DEAD='hard_cap_cards=["corruption","barricade","masterreality","apotheosis","electrodynamics","establishment"]'
ev() { # tag, models to add to the reports
  export V27_DATA=$R/data/training_data_v27 V27_OUT=$R/model_objects/bench/v27_stress_newtest PYTHONPATH=$R/ui/server:$R/scripts
  E=fnn_v26_final_pre2,fnn_v26_final_pre4,fnn_v26_final,fnn_v26_hardcap6_w15,fnn_v26_hardcap6,fnn_v26_ft_mt_hp_gold_boss_fixrecipe_every4_b256_ep40
  B=fnn_v27b_ctrl_hp_gold_boss_asc_ep10; FM=fnn_v27_fm32_adam_ep10
  python3 scripts/v27_compare.py score models=$2 && V27_EXTRA=$B,$FM,$DS,$ST10,$2 python3 scripts/v27_compare.py report
  python3 scripts/v27_stress.py score models=fnn_v27_ctrl_hp_gold_boss_asc_ep10,$B,$FM,$DS,$ST10,$2,$E tag=$1 && python3 scripts/v27_recal_scores.py tag=$1 && V27_GROUP=$B,$FM,$DS,$ST10,$2 python3 scripts/v27_stress.py report tag=${1}r
}
until grep -q "QUEUE DONE $ST40" /tmp/st40_queue.out || grep -q "QUEUE FAILED $ST40" /tmp/st40_queue.out; do sleep 60; done
echo "ST40 finished $(date +%H:%M)"
ev s40 $ST40 > /tmp/s40_eval.log 2>&1; echo "ST40 eval done $(date +%H:%M)"
[ -e data/training_data_v27b/pre_training_alpha ] || ln -s ../training_data_v27b_alpha/pre_training_alpha data/training_data_v27b/pre_training_alpha
prev=""
for k in 0 1 2 3; do
  n=${AL}_$k; want=model_objects/dev/$n/pre_training_alpha_epoch_0.pth
  init=""; [ -n "$prev" ] && init="init_from=$prev"
  for try in 1 2 3; do
    $PY -u scripts/train_model.py --set model_version=$n data_dir_name=training_data_v27b dropout=0.1 batch_size=64 lr=0.001 lr_schedule=constant prefetch_batches=8 'extra_features=["hp","gold","boss","asc"]' copy_flip_weight=1 "$DEAD" baselines=false $ARCH \
      'stages=["pre_training_alpha"]' 'epochs={"pre_training_alpha":1}' max_train_rows=14400000 log_experiment=false save_production=false $init >> model_objects/dev_logs_$n.txt 2>&1 &
    pid=$!
    while kill -0 $pid 2>/dev/null; do
      sleep 60
      if [ $(( $(date +%s) - $(stat -f %m model_objects/dev_logs_$n.txt) )) -gt 2700 ]; then echo "CHAIN STALL $n $(date +%H:%M), killing"; kill -9 $pid; fi
    done
    wait $pid
    [ -f $want ] && break
    echo "CHAIN RETRY $n try $try $(date +%H:%M)"
  done
  [ -f $want ] || { echo "CHAIN FAILED alpha epoch $k $(date +%H:%M)"; exit 1; }
  prev=$want; echo "ALPHA epoch $((k+1))/4 done $(date +%H:%M)"
done
D=training_data_v27b NAME=$NAME EP=10 LR=0.001 INIT=$prev SET="$ARCH" scripts/v27_control_queue.sh > /tmp/stpre4_queue.out 2>&1
ev spre $NAME > /tmp/spre_eval.log 2>&1; echo "CHAIN DONE $(date +%H:%M)"
