#!/bin/bash
# 2026-11-29: option D of the epochs pilot (chain 13): pretrain 3 + finetune 10 on the censored-abandons target, seed 1. A's finished pretrain stage is reused (copied from A's checkpoint folder), only the
# finetune stage runs (10 epochs, about 32 min each, 5.3 h). Waits for chain 13 to finish (one training process at a time), then benches A, B, C, D against the old seed-1 model (bench v2_epochs_pilot_d,
# cached scores of A, B, C are reused). Same restart-with-resume pattern as chains 11 and 13.
cd "$(dirname "$0")/.."
PY=../sts_cockpit_venv/bin/python; LOG=data/pipeline/logs; R=runs
stamp() { echo "V2CHAIN14 $* $(date '+%m-%d %H:%M')"; }
A=set_V9c_d128L4attn_surv_s1_1129; B=set_V9c_d128L4attn_surv_ft3_s1_1129; C=set_V9c_d128L4attn_surv_pre6_s1_1129; D=set_V9c_d128L4attn_surv_ft10_s1_1129
while pgrep -f v2_chain13.sh > /dev/null || [ ! -f model_objects/$R/${A}_ckpt/pretrain_done.pt ]; do sleep 60; done
mkdir -p model_objects/$R/${D}_ckpt; [ -f model_objects/$R/${D}_ckpt/pretrain_done.pt ] || cp model_objects/$R/${A}_ckpt/pretrain_done.pt model_objects/$R/${D}_ckpt/
tries=0
while [ ! -f model_objects/$R/$D.pt ]; do
  tries=$((tries + 1)); [ $tries -gt 16 ] && { stamp "GAVE UP $D"; exit 1; }
  $PY -I -u scripts/train_set.py --save-as $R/$D --device mps --d 128 --layers 4 --pool attn --head survival --features V9 --seed 1 --censor-abandons --resume --stop-epoch 2 --ft-epochs 10 >> $LOG/v2_train_$D.log 2>&1
  stamp "$D attempt $tries exit $?"
done
stamp "trained $D: $(grep 'finetune (all floors)' $LOG/v2_train_$D.log | cut -c1-140)"
M=""; for m in $A $B $C $D; do [ -f model_objects/$R/$m.pt ] && M="$M,$R/$m"; done
$PY -I scripts/interaction_bench.py --models ${M#,},$R/set_V9_d128L4attn_surv_s1_1128 --reference $R/set_V9_d128L4attn_surv_s1_1128 --name v2_epochs_pilot_d --sections lift --device mps > $LOG/v2_epochs_pilot_d_bench.log 2>&1 && stamp "bench done" || stamp "bench FAILED"
stamp DONE
