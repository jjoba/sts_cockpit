#!/bin/bash
# 2026-11-26: larger set transformers on the 2026-11-14 snapshots (same data and test set as set_V6_fliphard_s0_1126, d64 x 2 layers (variants: wide d128 L2, deep d64 L4, wide+deep d128 L4)), then the data catch-up from the paged API.
#  1. wide (d128, 2 layers), deep (d64, 4 layers), wide+deep (d128, 4 layers), one after the other on the GPU; bench with production and the d64 model (reference: current)
#  2. when the paged download (scripts/download_delta.py -> data/delta_2026-11-13_to_11-26) has finished: dedupe, rebuild the data (pipeline to decisions), retrain the MLP baseline
#     (--promote never), then retrain the d64 model and the best variant on the new data and bench them. The data steps wait for step 1 because they rewrite the snapshots train_set.py reads.
cd "$(dirname "$0")/.."
while pgrep -f train_set.py > /dev/null; do sleep 30; done   # a run started by an earlier copy of this script (wide, restarted 11-26) finishes first
PY=../sts_cockpit_venv/bin/python
LOG=data/pipeline/logs
stamp() { echo "V2CHAIN2 $* $(date '+%m-%d %H:%M')"; }
train() { # tag d layers; skipped when its model file already exists
  [ -f model_objects/runs/set_V6_fliphard_$1_s0_1126.pt ] && { stamp "have $1: $(grep 'finetune (all floors)' $LOG/v2_train_$1.log | cut -c1-120)"; return 0; }
  $PY -I -u scripts/train_set.py --save-as runs/set_V6_fliphard_$1_s0_1126 --device mps --d $2 --layers $3 > $LOG/v2_train_$1.log 2>&1 || { stamp "TRAIN $1 FAILED"; return 1; }
  stamp "trained $1: $(grep 'finetune (all floors)' $LOG/v2_train_$1.log | cut -c1-120)"
}
train wide 128 2; train deep 64 4; train widedeep 128 4
models=production/current,runs/set_V6_fliphard_s0_1126; for t in wide deep widedeep; do [ -f model_objects/runs/set_V6_fliphard_${t}_s0_1126.pt ] && models=$models,runs/set_V6_fliphard_${t}_s0_1126; done
stamp bench $models
$PY -I scripts/interaction_bench.py --models $models --name v2_set_variants --sections lift,picks,multipicks,upgrades,copies --reference current > $LOG/v2_bench_variants.log 2>&1 || stamp "BENCH FAILED"
stamp "variants done; waiting for the paged download"
while pgrep -f download_delta.py > /dev/null; do sleep 60; done
n=$(ls data/delta_2026-11-13_to_11-26/page_*.jsonl.gz 2>/dev/null | wc -l); stamp "download ended with $n pages: $(tail -2 data/delta_2026-11-13_to_11-26.log | tr '\n' ' ')"
[ $n -gt 0 ] || { stamp "no pages, stopping"; exit 1; }
$PY -I scripts/dedupe_delta.py data/raw data/delta_2026-11-13_to_11-26 data/delta_2026-11-13_to_11-26_new_only.jsonl.gz > $LOG/v2_dedupe.log 2>&1 || { stamp "DEDUPE FAILED"; exit 1; }
stamp "dedupe: $(tail -1 $LOG/v2_dedupe.log)"
$PY -I scripts/pipeline.py --no-pull --to decisions > $LOG/v2_pipeline_data.log 2>&1 || { stamp "PIPELINE FAILED (data), stopping"; exit 1; }
stamp "data rebuilt, MLP baseline"
$PY -I scripts/pipeline.py --no-pull --from train --to promote --promote never > $LOG/v2_pipeline_mlp.log 2>&1 || stamp "MLP BASELINE FAILED, continuing"
mlp=$(ls -t model_objects/runs/V6_fliphard_s0_*.pt 2>/dev/null | head -1); mlp=${mlp#model_objects/}; mlp=${mlp%.pt}
best=""; bv=9
for t in wide deep widedeep; do v=$(grep 'finetune (all floors)' $LOG/v2_train_$t.log 2>/dev/null | sed 's/.*val \([0-9.]*\).*/\1/'); [ -n "$v" ] && [ $(echo "$v < $bv" | bc) = 1 ] && { bv=$v; best=$t; }; done
stamp "best variant on old data: ${best:-none} ($bv); retraining d64 and it on new data"
models=production/current,$mlp
$PY -I -u scripts/train_set.py --save-as runs/set_V6_fliphard_s0_new --device mps > $LOG/v2_train_new_d64.log 2>&1 && models=$models,runs/set_V6_fliphard_s0_new
if [ -n "$best" ]; then
  case $best in wide) a="--d 128 --layers 2";; deep) a="--d 64 --layers 4";; widedeep) a="--d 128 --layers 4";; esac
  $PY -I -u scripts/train_set.py --save-as runs/set_V6_fliphard_${best}_s0_new --device mps $a > $LOG/v2_train_new_$best.log 2>&1 && models=$models,runs/set_V6_fliphard_${best}_s0_new
fi
stamp bench $models
$PY -I scripts/interaction_bench.py --models $models --name v2_set_newdata --sections lift,picks,multipicks,upgrades,copies --reference $mlp > $LOG/v2_bench_new.log 2>&1 || stamp "BENCH FAILED"
stamp DONE
