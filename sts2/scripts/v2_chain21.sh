#!/bin/bash
# 2026-12-01: H = the E recipe (pretrain 10 + finetune 1 all floors, seed 1, censored abandons) on the data rebuilt with the edited/impossible-run filter (make_split.py: floors > 51, max HP > 250, gold > 3000;
# 1,708 runs removed: 1,542 pretrain, 141 finetune, 25 test; relic vocab 356 -> 352). Old data backed up in data/archive_prefilter/. Bench on the NEW test set: H, E (old data) and the old seed-1 model against the old model.
cd "$(dirname "$0")/.."
PY=../sts_cockpit_venv/bin/python; LOG=data/pipeline/logs; R=runs
stamp() { echo "V2CHAIN21 $* $(date '+%m-%d %H:%M')"; }
caffeinate -i -w $$ &
E=set_V9c_d128L4attn_surv_pre10_s1_1129; H=set_V9c_d128L4attn_surv_pre10_filt_s1_1201
tries=0
while [ ! -f model_objects/$R/$H.pt ]; do
  tries=$((tries + 1)); [ $tries -gt 16 ] && { stamp "GAVE UP $H"; break; }
  $PY -I -u scripts/train_set.py --save-as $R/$H --device mps --d 128 --layers 4 --pool attn --head survival --features V9 --seed 1 --censor-abandons --resume --stop-epoch 2 --pre-epochs 10 >> $LOG/v2_train_$H.log 2>&1
  stamp "$H attempt $tries exit $?"
done
stamp "trained $H: $(grep 'finetune (all floors)' $LOG/v2_train_$H.log | cut -c1-140)"
$PY -I scripts/interaction_bench.py --models $R/$H,$R/$E,$R/set_V9_d128L4attn_surv_s1_1128 --reference set_V9_d128L4attn_surv_s1_1128 --name v2_filter_pilot --sections lift --device mps > $LOG/v2_filter_pilot_bench.log 2>&1 && stamp "bench done" || stamp "bench FAILED"
stamp DONE
