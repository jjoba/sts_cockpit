#!/bin/bash
# 2026-11-30: seeds 0 and 2 of recipe E (pretrain 10 + finetune 1, V9 inputs, survival head, censored abandons), for a 3-seed ensemble with E itself (seed 1, set_V9c_d128L4attn_surv_pre10_s1_1129).
# Each seed about 6.4 h from scratch, one process at a time (restart-with-resume every 2 epochs, as chains 11, 13, 15). Then ensemble_eval.py (members s0, s1 = E, s2; others production/current = E, which is
# also member s1, so the lift over the single model is the ensemble gain) as bench v10_ensemble. Nothing is promoted here: promote_ensemble.py is a manual step after reading the bench.
cd "$(dirname "$0")/.."
PY=../sts_cockpit_venv/bin/python; LOG=data/pipeline/logs; R=runs
stamp() { echo "V2CHAIN17 $* $(date '+%m-%d %H:%M')"; }
caffeinate -i -w $$ &
train() {  # seed
  s=$1; n=set_V9c_d128L4attn_surv_pre10_s${s}_1129; tries=0
  while [ ! -f model_objects/$R/$n.pt ]; do
    tries=$((tries + 1)); [ $tries -gt 14 ] && { stamp "GAVE UP $n"; return 1; }
    $PY -I -u scripts/train_set.py --save-as $R/$n --device mps --d 128 --layers 4 --pool attn --head survival --features V9 --seed $s --censor-abandons --resume --stop-epoch 2 --pre-epochs 10 >> $LOG/v2_train_$n.log 2>&1
    stamp "$n attempt $tries exit $?"
  done
  stamp "trained $n: $(grep 'finetune (all floors)' $LOG/v2_train_$n.log | cut -c1-140)"
}
train 0
train 2
M=""; for s in 0 1 2; do [ -f model_objects/$R/set_V9c_d128L4attn_surv_pre10_s${s}_1129.pt ] && M="$M,$R/set_V9c_d128L4attn_surv_pre10_s${s}_1129"; done
$PY -I scripts/ensemble_eval.py --members ${M#,} --others production/current --name v10_ensemble --device mps > $LOG/v2_v10_ensemble_eval.log 2>&1 && stamp "ensemble_eval done" || stamp "ensemble_eval FAILED"
stamp DONE
