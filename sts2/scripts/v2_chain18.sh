#!/bin/bash
# 2026-12-01: (1) promote the 3-seed E-recipe ensemble (members pre10 s0, s1 = E, s2; bench v10_ensemble) with promote_ensemble.py (gates + Platt refit); the old-recipe V9 ensemble (manifest, calibration, member
# files) is archived under model_objects/production/archive/ensemble_v9_old/ first. (2) finetune-stage regularization pilot: E's finished pretrain stage (pretrain_done.pt, copied) with a different
# finetune each time, seed 1, censored target, same data and seed as E (E: lr ratio 0.06, dropout 0.1, wd 0.01, 1 epoch, val 0.5276):
#   ftr02    lr ratio 0.02 (3x lower), 1 epoch          ftr20   lr ratio 0.2 (3.3x higher), 1 epoch
#   ftdo25   finetune dropout 0.25, 1 epoch              ftdo25e3  finetune dropout 0.25, 3 epochs (the 3-epoch schedule anneals fully; F showed val rising over 10 epochs without regularization)
# then one bench (v2_ft_reg_pilot) of the four against E. One process at a time. Weight decay is not varied: at lr 6e-5 the decay (lr x wd) is negligible whatever wd is.
cd "$(dirname "$0")/.."
PY=../sts_cockpit_venv/bin/python; LOG=data/pipeline/logs; R=runs; P=model_objects/production
stamp() { echo "V2CHAIN18 $* $(date '+%m-%d %H:%M')"; }
caffeinate -i -w $$ &
E=set_V9c_d128L4attn_surv_pre10_s1_1129
MEM=$R/set_V9c_d128L4attn_surv_pre10_s0_1129,$R/$E,$R/set_V9c_d128L4attn_surv_pre10_s2_1129
# 1. ensemble promotion
if [ -f $P/ensemble.json ] && grep -q "v9_ensemble" $P/ensemble.json; then
  mkdir -p $P/archive/ensemble_v9_old
  cp $P/ensemble.json $P/archive/ensemble_v9_old/; [ -f $P/ensemble.calibration.json ] && cp $P/ensemble.calibration.json $P/archive/ensemble_v9_old/
  mv $P/ensemble/*.pt $P/archive/ensemble_v9_old/ 2>/dev/null
  stamp "old ensemble archived"
fi
$PY -I scripts/promote_ensemble.py --members $MEM --bench v10_ensemble --reason "3 seeds of recipe E (10 pretrain + 1 finetune, censored abandons)" > $LOG/v2_promote_ensemble_v10.log 2>&1 && stamp "ensemble promoted" || stamp "ensemble promotion FAILED/REFUSED (see v2_promote_ensemble_v10.log)"
# 2. finetune regularization pilot
run() {  # name, extra args
  n=set_V9c_d128L4attn_surv_pre10_$1_s1_1129; shift; tries=0
  mkdir -p model_objects/$R/${n}_ckpt; [ -f model_objects/$R/${n}_ckpt/pretrain_done.pt ] || cp model_objects/$R/${E}_ckpt/pretrain_done.pt model_objects/$R/${n}_ckpt/
  while [ ! -f model_objects/$R/$n.pt ]; do
    tries=$((tries + 1)); [ $tries -gt 6 ] && { stamp "GAVE UP $n"; return 1; }
    $PY -I -u scripts/train_set.py --save-as $R/$n --device mps --d 128 --layers 4 --pool attn --head survival --features V9 --seed 1 --censor-abandons --resume --stop-epoch 2 "$@" >> $LOG/v2_train_$n.log 2>&1
    stamp "$n attempt $tries exit $?"
  done
  stamp "trained $n: $(grep 'finetune (all floors)' $LOG/v2_train_$n.log | cut -c1-140)"
}
run ftr02 --ft-ratio 0.02
run ftr20 --ft-ratio 0.2
run ftdo25 --ft-dropout 0.25
run ftdo25e3 --ft-dropout 0.25 --ft-epochs 3
M=""; for v in ftr02 ftr20 ftdo25 ftdo25e3; do f=$R/set_V9c_d128L4attn_surv_pre10_${v}_s1_1129; [ -f model_objects/$f.pt ] && M="$M,$f"; done
$PY -I scripts/interaction_bench.py --models $R/$E${M} --reference $E --name v2_ft_reg_pilot --sections lift --device mps > $LOG/v2_ft_reg_pilot_bench.log 2>&1 && stamp "bench done" || stamp "bench FAILED"
stamp DONE
