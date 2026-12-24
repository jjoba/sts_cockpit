#!/bin/bash
# 2026-12-03: V10 (V9 + held potions) pilot. E recipe (pretrain 10 + finetune 1 all floors, d128 L4 attn, survival head, censored abandons, seed 1), filtered data, one V10 run and one V9 control on
# the same data and seed (E predates the filtered rebuild; the filtered d128 control was never run). About 6.5 h each (V10 needs the potion sidecar, data/snapshots/potions.csv.gz, and a longer data build).
# Potion inputs: held counts per potion id, tokens in the set; rows after the first inconsistent floor are 'potions unknown' (potion_util.py).
cd "$(dirname "$0")/.."
PY=../sts_cockpit_venv/bin/python; LOG=data/pipeline/logs; R=runs
stamp() { echo "V2CHAIN24 $* $(date '+%m-%d %H:%M')"; }
caffeinate -i -w $$ &
E=set_V9c_d128L4attn_surv_pre10_s1_1129
A=set_V10_d128L4attn_surv_pre10_filt_s1_1203; B=set_V9c_d128L4attn_surv_pre10_filt_s1_1203
run() {   # name, features
  local N=$1; local F=$2; shift; shift; local tries=0
  while [ ! -f model_objects/$R/$N.pt ]; do
    tries=$((tries + 1)); [ $tries -gt 16 ] && { stamp "GAVE UP $N"; break; }
    $PY -I -u scripts/train_set.py --save-as $R/$N --device mps --d 128 --layers 4 --pool attn --head survival --features $F --seed 1 --censor-abandons --resume --stop-epoch 2 --pre-epochs 10 "$@" >> $LOG/v2_train_$N.log 2>&1
    stamp "$N attempt $tries exit $?"
  done
  stamp "trained $N: $(grep 'finetune (all floors)' $LOG/v2_train_$N.log | cut -c1-140)"
}
run $A V10
run $B V9
$PY -I scripts/interaction_bench.py --models $R/$A,$R/$B,$R/$E --reference $B --name v10_potion_pilot --sections lift --device mps > $LOG/v10_potion_pilot_bench.log 2>&1 && stamp "bench done" || stamp "bench FAILED"
stamp DONE
