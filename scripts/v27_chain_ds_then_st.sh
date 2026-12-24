#!/bin/bash
# Waits for the Deep Set run to finish, evaluates it (all floor compare + stress, report files tagged ds), then starts the set transformer run (no positional embeddings, size feature).
cd "$(dirname "$0")/.."
R=$PWD
DS=fnn_v27b_ds_hp_gold_boss_asc_ep10
ST=fnn_v27b_st_hp_gold_boss_asc_ep10
until grep -q "QUEUE DONE $DS" /tmp/ds_queue.out || grep -q "QUEUE FAILED $DS" /tmp/ds_queue.out; do sleep 60; done
echo "DS finished $(date +%H:%M)"
export V27_DATA=$R/data/training_data_v27 V27_OUT=$R/model_objects/bench/v27_stress_newtest PYTHONPATH=$R/ui/server:$R/scripts
V27=fnn_v27_ctrl_hp_gold_boss_asc_ep10; B=fnn_v27b_ctrl_hp_gold_boss_asc_ep10; FM=fnn_v27_fm32_adam_ep10
E=fnn_v26_final_pre2,fnn_v26_final_pre4,fnn_v26_final,fnn_v26_hardcap6_w15,fnn_v26_hardcap6,fnn_v26_ft_mt_hp_gold_boss_fixrecipe_every4_b256_ep40
(
  python3 scripts/v27_compare.py score models=$DS && V27_EXTRA=$B,$FM,$DS python3 scripts/v27_compare.py report
  python3 scripts/v27_stress.py score models=$V27,$B,$FM,$DS,$E tag=ds && python3 scripts/v27_recal_scores.py tag=ds && V27_GROUP=$B,$FM,$DS python3 scripts/v27_stress.py report tag=dsr
) > /tmp/ds_eval.log 2>&1
echo "DS eval done $(date +%H:%M)"
D=training_data_v27b NAME=$ST EP=10 LR=0.001 SET="architecture=set set_layers=2 set_size=true optimizer=adam" scripts/v27_control_queue.sh > /tmp/st_queue.out 2>&1
