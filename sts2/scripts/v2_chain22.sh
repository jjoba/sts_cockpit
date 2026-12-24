#!/bin/bash
# 2026-12-01: d256 x 4 layers (4.56M parameters) on the E recipe (pretrain 10 + finetune 1 all floors, seed 1, censored abandons), on the data rebuilt with the edited-run filter.
# GPU memory scales with micro-batch x width (about 8 GB at 2048 x 128, 18 GB Mac), so --accum 4 runs every batch of 2048 as 4 micro-batches of 512 (same update, tested equal to 4e-7).
# Measured: d256 costs 1.97 s per 2048 rows vs 0.89 for d128, so about 78 min per pretrain epoch, about 14 h in all. Bench on the new test set: d256, E and the old seed-1 model against the old model.
cd "$(dirname "$0")/.."
PY=../sts_cockpit_venv/bin/python; LOG=data/pipeline/logs; R=runs
stamp() { echo "V2CHAIN22 $* $(date '+%m-%d %H:%M')"; }
caffeinate -i -w $$ &
E=set_V9c_d128L4attn_surv_pre10_s1_1129; W=set_V9c_d256L4attn_surv_pre10_filt_s1_1201
tries=0
while [ ! -f model_objects/$R/$W.pt ]; do
  tries=$((tries + 1)); [ $tries -gt 16 ] && { stamp "GAVE UP $W"; break; }
  $PY -I -u scripts/train_set.py --save-as $R/$W --device mps --d 256 --layers 4 --pool attn --head survival --features V9 --seed 1 --censor-abandons --resume --stop-epoch 2 --pre-epochs 10 --accum 4 >> $LOG/v2_train_$W.log 2>&1
  stamp "$W attempt $tries exit $?"
done
stamp "trained $W: $(grep 'finetune (all floors)' $LOG/v2_train_$W.log | cut -c1-140)"
$PY -I scripts/interaction_bench.py --models $R/$W,$R/$E,$R/set_V9_d128L4attn_surv_s1_1128 --reference set_V9_d128L4attn_surv_s1_1128 --name v2_width_d256 --sections lift --device mps > $LOG/v2_width_d256_bench.log 2>&1 && stamp "bench done" || stamp "bench FAILED"
stamp DONE
