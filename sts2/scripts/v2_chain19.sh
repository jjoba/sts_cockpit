#!/bin/bash
# 2026-12-01: width test: d256 x 4 layers (E is d128 x 4), same recipe as E otherwise (V9 inputs, survival head, attention pool, censored abandons, seed 1, pretrain 10 + finetune 1, lr 1e-3, dropout 0.1, 4 heads).
# Restart-with-resume every 2 epochs (as chains 13-18), up to 14 restarts. Then bench v2_width_d256 (the d256 model against E, reference E).
cd "$(dirname "$0")/.."
PY=../sts_cockpit_venv/bin/python; LOG=data/pipeline/logs; R=runs
stamp() { echo "V2CHAIN19 $* $(date '+%m-%d %H:%M')"; }
caffeinate -i -w $$ &
E=set_V9c_d128L4attn_surv_pre10_s1_1129; W=set_V9c_d256L4attn_surv_pre10_s1_1129
tries=0
while [ ! -f model_objects/$R/$W.pt ]; do
  tries=$((tries + 1)); [ $tries -gt 14 ] && { stamp "GAVE UP $W"; break; }
  $PY -I -u scripts/train_set.py --save-as $R/$W --device mps --d 256 --layers 4 --pool attn --head survival --features V9 --seed 1 --censor-abandons --resume --stop-epoch 2 --pre-epochs 10 >> $LOG/v2_train_$W.log 2>&1
  stamp "$W attempt $tries exit $?"
done
stamp "trained $W: $(grep 'finetune (all floors)' $LOG/v2_train_$W.log | cut -c1-140)"
$PY -I scripts/interaction_bench.py --models $R/$W,$R/$E --reference $E --name v2_width_d256 --sections lift --device mps > $LOG/v2_width_d256_bench.log 2>&1 && stamp "bench done" || stamp "bench FAILED"
stamp DONE
