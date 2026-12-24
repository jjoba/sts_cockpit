#!/bin/bash
# 2026-12-02: pretrain regularization pilot at d128 on the filtered data, E recipe (pretrain 10 + finetune 1 all floors, seed 1, censored abandons), one variant at a time:
#   do20 = pretrain dropout 0.2 (--dropout 0.2 --ft-dropout 0.1: the finetune stage keeps 0.1; attention-module dropout stays at 0.2 in finetune), wd10 = pretrain weight decay 0.1 (--pre-wd 0.1, finetune wd stays 0.01).
# About 6.5 h each. Bench at the end on the filtered test set: both variants, E (old data) and the old seed-1 model against the old model.
cd "$(dirname "$0")/.."
PY=../sts_cockpit_venv/bin/python; LOG=data/pipeline/logs; R=runs
stamp() { echo "V2CHAIN23 $* $(date '+%m-%d %H:%M')"; }
caffeinate -i -w $$ &
E=set_V9c_d128L4attn_surv_pre10_s1_1129
A=set_V9c_d128L4attn_surv_pre10_do20_filt_s1_1202; B=set_V9c_d128L4attn_surv_pre10_wd10_filt_s1_1202
run() {   # name, extra flags
  local N=$1; shift; local tries=0
  while [ ! -f model_objects/$R/$N.pt ]; do
    tries=$((tries + 1)); [ $tries -gt 16 ] && { stamp "GAVE UP $N"; break; }
    $PY -I -u scripts/train_set.py --save-as $R/$N --device mps --d 128 --layers 4 --pool attn --head survival --features V9 --seed 1 --censor-abandons --resume --stop-epoch 2 --pre-epochs 10 "$@" >> $LOG/v2_train_$N.log 2>&1
    stamp "$N attempt $tries exit $?"
  done
  stamp "trained $N: $(grep 'finetune (all floors)' $LOG/v2_train_$N.log | cut -c1-140)"
}
run $A --dropout 0.2 --ft-dropout 0.1
run $B --pre-wd 0.1
$PY -I scripts/interaction_bench.py --models $R/$A,$R/$B,$R/$E,$R/set_V9_d128L4attn_surv_s1_1128 --reference set_V9_d128L4attn_surv_s1_1128 --name v2_pre_reg_pilot --sections lift --device mps > $LOG/v2_pre_reg_pilot_bench.log 2>&1 && stamp "bench done" || stamp "bench FAILED"
stamp DONE
