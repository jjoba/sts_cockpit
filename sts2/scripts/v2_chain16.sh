#!/bin/bash
# 2026-11-30: option F of the epochs pilot: E's pretrain stage (10 epochs, finished) + finetune 10 (one-cycle over 10 epochs, about 31 min each, 5.3 h). E's pretrain_done.pt is copied, only the finetune stage runs.
# Then benches E and F against the old seed-1 model and production (bare --reference name: the bench keys models by name).
cd "$(dirname "$0")/.."
PY=../sts_cockpit_venv/bin/python; LOG=data/pipeline/logs; R=runs
stamp() { echo "V2CHAIN16 $* $(date '+%m-%d %H:%M')"; }
caffeinate -i -w $$ &
E=set_V9c_d128L4attn_surv_pre10_s1_1129; F=set_V9c_d128L4attn_surv_pre10_ft10_s1_1129
mkdir -p model_objects/$R/${F}_ckpt; [ -f model_objects/$R/${F}_ckpt/pretrain_done.pt ] || cp model_objects/$R/${E}_ckpt/pretrain_done.pt model_objects/$R/${F}_ckpt/
tries=0
while [ ! -f model_objects/$R/$F.pt ]; do
  tries=$((tries + 1)); [ $tries -gt 16 ] && { stamp "GAVE UP $F"; break; }
  $PY -I -u scripts/train_set.py --save-as $R/$F --device mps --d 128 --layers 4 --pool attn --head survival --features V9 --seed 1 --censor-abandons --resume --stop-epoch 2 --ft-epochs 10 >> $LOG/v2_train_$F.log 2>&1
  stamp "$F attempt $tries exit $?"
done
stamp "trained $F: $(grep 'finetune (all floors)' $LOG/v2_train_$F.log | cut -c1-140)"
$PY -I scripts/interaction_bench.py --models $R/$F,$R/$E,$R/set_V9_d128L4attn_surv_s1_1128 --reference set_V9_d128L4attn_surv_s1_1128 --name v2_epochs_pilot_f --sections lift --device mps > $LOG/v2_epochs_pilot_f_bench.log 2>&1 && stamp "bench done" || stamp "bench FAILED"
stamp DONE
