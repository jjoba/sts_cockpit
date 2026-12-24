#!/bin/bash
# 2026-11-29: epochs pilot on the censored-abandons target (one seed, 1; V9 survival d128 x 4 attention, same recipe as chains 10-11 except --censor-abandons).
#   A  pretrain 3 + finetune 1   baseline on the new target (the old recipe)             set_V9c_d128L4attn_surv_s1_1129
#   B  pretrain 3 + finetune 3   A's finished pretrain stage reused (its checkpoint is copied), only the finetune stage is rerun   ..._ft3_s1_1129
#   C  pretrain 6 + finetune 1   from scratch                                              ..._pre6_s1_1129
# then the bench (lift, every-state test, finished runs): A, B, C against the old abandons-as-losses seed-1 model (set_V9_d128L4attn_surv_s1_1128, the reference), bench name v2_epochs_pilot.
# One process at a time; each stops after 2 epochs (--stop-epoch 2, exit 3) and is restarted with --resume (bounds memory growth, a crash costs one epoch), up to 12 restarts.
cd "$(dirname "$0")/.."
PY=../sts_cockpit_venv/bin/python; LOG=data/pipeline/logs; R=runs
stamp() { echo "V2CHAIN13 $* $(date '+%m-%d %H:%M')"; }
train() {  # name, extra args
  n=$1; shift; tries=0
  while [ ! -f model_objects/$R/$n.pt ]; do
    tries=$((tries + 1)); [ $tries -gt 12 ] && { stamp "GAVE UP $n"; return 1; }
    $PY -I -u scripts/train_set.py --save-as $R/$n --device mps --d 128 --layers 4 --pool attn --head survival --features V9 --seed 1 --censor-abandons --resume --stop-epoch 2 "$@" >> $LOG/v2_train_$n.log 2>&1
    stamp "$n attempt $tries exit $?"
  done
  stamp "trained $n: $(grep 'finetune (all floors)' $LOG/v2_train_$n.log | cut -c1-140)"
}
A=set_V9c_d128L4attn_surv_s1_1129; B=set_V9c_d128L4attn_surv_ft3_s1_1129; C=set_V9c_d128L4attn_surv_pre6_s1_1129
train $A
if [ ! -f model_objects/$R/$B.pt ] && [ -f model_objects/$R/${A}_ckpt/pretrain_done.pt ]; then
  mkdir -p model_objects/$R/${B}_ckpt; cp model_objects/$R/${A}_ckpt/pretrain_done.pt model_objects/$R/${B}_ckpt/
fi
train $B --ft-epochs 3
train $C --pre-epochs 6
$PY -I scripts/interaction_bench.py --models $R/$A,$R/$B,$R/$C,$R/set_V9_d128L4attn_surv_s1_1128 --reference $R/set_V9_d128L4attn_surv_s1_1128 --name v2_epochs_pilot --sections lift --device mps > $LOG/v2_epochs_pilot_bench.log 2>&1 && stamp "bench done" || stamp "bench FAILED"
stamp DONE
