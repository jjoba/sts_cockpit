#!/bin/bash
# 2026-12-01: option G of the finetune pilot: E's pretrain stage (10 epochs, finished) + finetune on 4 random floors per run drawn afresh each epoch (--ft-sample 4, weights rows-in-run / 4),
# 8 short epochs, one-cycle over the stage (about 290 steps each, ~2,300 in all vs 2,074 for E's one all-floor epoch). Question: is finetune overfitting about the 28 correlated rows per run (pretrain has 4)?
# E's pretrain_done.pt is copied, only the finetune stage runs. Bench: G, E and the old seed-1 model against the old model.
cd "$(dirname "$0")/.."
PY=../sts_cockpit_venv/bin/python; LOG=data/pipeline/logs; R=runs
stamp() { echo "V2CHAIN20 $* $(date '+%m-%d %H:%M')"; }
caffeinate -i -w $$ &
E=set_V9c_d128L4attn_surv_pre10_s1_1129; G=set_V9c_d128L4attn_surv_pre10_ftS4x8_s1_1201
mkdir -p model_objects/$R/${G}_ckpt; [ -f model_objects/$R/${G}_ckpt/pretrain_done.pt ] || cp model_objects/$R/${E}_ckpt/pretrain_done.pt model_objects/$R/${G}_ckpt/
tries=0
while [ ! -f model_objects/$R/$G.pt ]; do
  tries=$((tries + 1)); [ $tries -gt 8 ] && { stamp "GAVE UP $G"; break; }
  $PY -I -u scripts/train_set.py --save-as $R/$G --device mps --d 128 --layers 4 --pool attn --head survival --features V9 --seed 1 --censor-abandons --resume --stop-epoch 4 --ft-epochs 8 --ft-sample 4 >> $LOG/v2_train_$G.log 2>&1
  stamp "$G attempt $tries exit $?"
done
stamp "trained $G: $(grep 'finetune (all floors)' $LOG/v2_train_$G.log | cut -c1-140)"
$PY -I scripts/interaction_bench.py --models $R/$G,$R/$E,$R/set_V9_d128L4attn_surv_s1_1128 --reference set_V9_d128L4attn_surv_s1_1128 --name v2_ft_sample_pilot --sections lift --device mps > $LOG/v2_ft_sample_pilot_bench.log 2>&1 && stamp "bench done" || stamp "bench FAILED"
stamp DONE
