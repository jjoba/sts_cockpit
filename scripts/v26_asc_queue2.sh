#!/bin/bash
# v26 ascension queue (outstanding_experiments.md item 18): finetuning on every ascension (A0 to A20) with the ascension input, against the A20 only boss model.
# Waits for the data build (TRAINING_DIR=training_data_v26_asc DESTINATIONS=finetuning FINETUNE_MIN_ASCENSION=0), then trains one model at a time (the experiments file
# is not safe to append to in parallel) and runs the same evaluation after each: the usual metrics (train_model.py), then card and relic interactions: combos, upgrades,
# card pick and boss relic pick agreement (interaction_bench.py), per head card effects (head_effects.py), boss relic calibration (relic_calibration.py) and the
# ascension monotonicity check. Progress lines start with QUEUE. Run from the project root.
cd "$(dirname "$0")/.."
PY=python3
D=training_data_v26_asc
V=training_data_v26_asc_a20 # A20 only view: every model is benched on the same A20 contexts
RECIPE="data_dir_name=$D batch_size=256 lr=0.12 upgrade_flip_every=4"
CTRL=fnn_v26_ft_mt_hp_gold_every4_b256_ep40
BOSS=fnn_v26_ft_mt_hp_gold_boss_every4_b256_ep40
A0=fnn_v26_ft_mt_hp_gold_boss_asc_a0_every4_b256_ep20
A1=fnn_v26_ft_mt_hp_gold_boss_asc_a1_every4_b256_ep20
NOASC=fnn_v26_ft_mt_hp_gold_boss_pooled_noasc_every4_b256_ep20
LOG=model_objects/bench/v26_asc
mkdir -p $LOG

# Resumed 2026-11-07 after run 3 was dropped: the data, view and decision arrays are done and the A0 model is still training
echo "QUEUE resumed, waiting for the A0 training $(date +%H:%M)"
while pgrep -f "scripts/train_model.py" > /dev/null; do sleep 30; done
EXTRACT=
train() { # name, extra args
  name=$1; shift
  echo "QUEUE START $name $(date +%H:%M)"
  if $PY scripts/train_model.py --set model_version=$name $RECIPE 'stages=["finetuning"]' 'epochs={"finetuning":20}' "$@" > model_objects/dev_logs_$name.txt 2>&1; then
    echo "QUEUE DONE $name $(date +%H:%M)"
  else
    echo "QUEUE FAILED $name $(date +%H:%M)"
  fi
}

evaluate() { # tag, models (comma separated), models with the ascension input
  tag=$1; models=$2; asc=$3
  wait $EXTRACT 2>/dev/null
  echo "QUEUE EVAL $tag $(date +%H:%M)"
  $PY scripts/eval_models.py $V $LOG/${tag}_baselines.csv ${models//,/ } > $LOG/${tag}_eval.log 2>&1 || echo "QUEUE FAILED eval_models $tag"
  DECISIONS_TAG=v26 $PY scripts/interaction_bench.py models=$models name=v26_asc_$tag data=$V sections=combos,upgrades,picks,agreement > $LOG/${tag}_bench.log 2>&1 || echo "QUEUE FAILED interaction_bench $tag"
  DECISIONS_TAG=v26 $PY scripts/head_effects.py models=$models name=v26_asc_${tag}_heads data=$V > $LOG/${tag}_heads.log 2>&1 || echo "QUEUE FAILED head_effects $tag"
  $PY scripts/relic_calibration.py models=$models name=v26_asc_${tag}_relics data=$V > $LOG/${tag}_relics.log 2>&1 || echo "QUEUE FAILED relic_calibration $tag"
  if [ -n "$asc" ]; then
    $PY scripts/ascension_check.py models=$asc,$BOSS name=v26_asc_${tag}_ascension data=$V > $LOG/${tag}_ascension.log 2>&1 || echo "QUEUE FAILED ascension_check $tag"
  fi
  echo "QUEUE EVAL DONE $tag $(date +%H:%M)"
}

# 1. every ascension, ascension input (trained by the first version of this queue)
evaluate a0 $CTRL,$BOSS,$A0 $A0
# 2. A1 and above (drops the A0 runs, a quarter of the pooled rows)
train $A1 'extra_features=["hp","gold","boss","asc"]' min_ascension=1
evaluate a0_a1 $CTRL,$BOSS,$A0,$A1 $A0,$A1
echo "QUEUE ALL DONE $(date +%H:%M)"
