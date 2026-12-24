#!/bin/bash
# 2026-11-29: option E of the epochs pilot: pretrain 10 + finetune 1 (one-cycle schedules, so a fresh 10-epoch cycle, not C extended), censored-abandons target, seed 1, from scratch (about 6.4 h).
# Waits for chain 14 (D) to finish, trains E, then benches A, B, C, D, E against the old seed-1 model (bench v2_epochs_pilot_all; cached scores reused). --reference takes the BARE model name
# (the bench keys models by name; chains 13 and 14 passed the path and their benches failed on a KeyError). Same restart-with-resume pattern as chains 11, 13, 14.
cd "$(dirname "$0")/.."
PY=../sts_cockpit_venv/bin/python; LOG=data/pipeline/logs; R=runs
stamp() { echo "V2CHAIN15 $* $(date '+%m-%d %H:%M')"; }
caffeinate -i -w $$ &
A=set_V9c_d128L4attn_surv_s1_1129; B=set_V9c_d128L4attn_surv_ft3_s1_1129; C=set_V9c_d128L4attn_surv_pre6_s1_1129; D=set_V9c_d128L4attn_surv_ft10_s1_1129; E=set_V9c_d128L4attn_surv_pre10_s1_1129
OLD=set_V9_d128L4attn_surv_s1_1128
while pgrep -f v2_chain14.sh > /dev/null; do sleep 30; done
tries=0
while [ ! -f model_objects/$R/$E.pt ]; do
  tries=$((tries + 1)); [ $tries -gt 14 ] && { stamp "GAVE UP $E"; break; }
  $PY -I -u scripts/train_set.py --save-as $R/$E --device mps --d 128 --layers 4 --pool attn --head survival --features V9 --seed 1 --censor-abandons --resume --stop-epoch 2 --pre-epochs 10 >> $LOG/v2_train_$E.log 2>&1
  stamp "$E attempt $tries exit $?"
done
stamp "trained $E: $(grep 'finetune (all floors)' $LOG/v2_train_$E.log | cut -c1-140)"
M=""; for m in $A $B $C $D $E; do [ -f model_objects/$R/$m.pt ] && M="$M,$R/$m"; done
$PY -I scripts/interaction_bench.py --models ${M#,},$R/$OLD --reference $OLD --name v2_epochs_pilot_all --sections lift --device mps > $LOG/v2_epochs_pilot_all_bench.log 2>&1 && stamp "bench done" || stamp "bench FAILED"
stamp DONE
