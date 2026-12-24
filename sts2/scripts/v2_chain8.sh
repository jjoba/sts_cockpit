#!/bin/bash
# 2026-11-27: V7 inputs (second act-3 boss + canonical floor for Golden Compass runs) on the 2026-11-14 snapshots: MLP 4x1024 (production size), MLP 4x128, set transformer d128 x 4 layers attention pooling with
# classifier heads, and the same with survival heads, seed 0, then a GPU bench (production/current is the V6 reference; the matched V7 MLP 4x1024 is the lift reference). Nothing is promoted.
cd "$(dirname "$0")/.."
PY=../sts_cockpit_venv/bin/python; LOG=data/pipeline/logs; R=runs
stamp() { echo "V2CHAIN8 $* $(date '+%m-%d %H:%M')"; }
run() { # name, command... ; skipped when model_objects/runs/<name>.pt exists
  n=$1; shift
  [ -f model_objects/$R/$n.pt ] && { stamp "have $n"; return 0; }
  "$@" > $LOG/v2_train_$n.log 2>&1 || { stamp "TRAIN $n FAILED"; return 1; }
  stamp "trained $n: $(grep 'finetune (all floors)' $LOG/v2_train_$n.log | cut -c1-120)"
}
run mlp_V7_fliphard_w1024_s0_1127 $PY -I -u scripts/train_mlp.py --save-as $R/mlp_V7_fliphard_w1024_s0_1127 --features V7 --width 1024 --depth 4
run mlp_V7_fliphard_w128_s0_1127 $PY -I -u scripts/train_mlp.py --save-as $R/mlp_V7_fliphard_w128_s0_1127 --features V7 --width 128 --depth 4
run set_V7_d128L4attn_clf_s0_1127 $PY -I -u scripts/train_set.py --save-as $R/set_V7_d128L4attn_clf_s0_1127 --device mps --d 128 --layers 4 --pool attn --head classifier --features V7
run set_V7_d128L4attn_surv_s0_1127 $PY -I -u scripts/train_set.py --save-as $R/set_V7_d128L4attn_surv_s0_1127 --device mps --d 128 --layers 4 --pool attn --head survival --features V7
m=production/current; for n in mlp_V7_fliphard_w1024_s0_1127 mlp_V7_fliphard_w128_s0_1127 set_V7_d128L4attn_clf_s0_1127 set_V7_d128L4attn_surv_s0_1127; do [ -f model_objects/$R/$n.pt ] && m=$m,$R/$n; done
stamp "bench $m"
$PY -I scripts/interaction_bench.py --device mps --models $m --name v2_v7_models --sections lift,picks,multipicks,upgrades,copies,combos --reference mlp_V7_fliphard_w1024_s0_1127 > $LOG/v2_bench_v7.log 2>&1 || stamp "BENCH FAILED"
stamp DONE
