#!/bin/bash
# 2026-11-25: sts2 v2 overnight chain. Run from sts2/ (nohup scripts/v2_chain.sh > data/pipeline/logs/v2_chain.log 2>&1 &).
#  1. data: retry scripts/pull_data.py every 30 min while the sts1 chain (PID $WAIT_PID) is running; the static exports returned 404 on 2026-11-25. When a pull works, the pipeline runs
#     pull..decisions (nice, 3 workers so the sts1 run is not squeezed for RAM). If no pull has worked by the time sts1 is done, step 3 is skipped and step 4 trains on the 2026-11-14 snapshots.
#  2. wait for the sts1 chain (v27_chain_pretrain.sh, ends with its evaluation) so the GPU and RAM are free.
#  3. only with new data: retrain the production MLP recipe on it (pipeline train + evaluate, --promote never) as the matched baseline.
#  4. train the set transformer (train_set.py, same V6 + flip + hard cap recipe) and bench it against production (and the retrained MLP). Nothing is promoted.
cd "$(dirname "$0")/.."
PY=../sts_cockpit_venv/bin/python
WAIT_PID=${WAIT_PID:-38897}
LOG=data/pipeline/logs
stamp() { echo "V2CHAIN $* $(date '+%m-%d %H:%M')"; }
fresh=0
stamp start, waiting for sts1 pid $WAIT_PID
while kill -0 $WAIT_PID 2>/dev/null && [ $fresh = 0 ]; do
  if nice -n 10 $PY -I scripts/pull_data.py --dry-run > $LOG/v2_pull_probe.log 2>&1 && nice -n 10 $PY -I scripts/pull_data.py > $LOG/v2_pull.log 2>&1; then
    stamp pull ok, running pipeline to decisions
    if nice -n 10 $PY -I scripts/pipeline.py --no-pull --to decisions --workers 3 > $LOG/v2_pipeline_data.log 2>&1; then fresh=1; stamp data caught up
    else stamp "PIPELINE FAILED after a good pull (see $LOG/v2_pipeline_data.log), stopping so the old snapshots are not mixed"; exit 1; fi
  else
    stamp pull failed "($(tail -c 150 $LOG/v2_pull.log 2>/dev/null | tr '\n' ' '))", retry in 30 min
    sleep 1800
  fi
done
while kill -0 $WAIT_PID 2>/dev/null; do sleep 60; done
stamp sts1 chain finished
if [ $fresh = 0 ]; then   # one last try, now that nothing else is running
  if $PY -I scripts/pull_data.py > $LOG/v2_pull.log 2>&1; then
    if $PY -I scripts/pipeline.py --no-pull --to decisions --workers 8 > $LOG/v2_pipeline_data.log 2>&1; then fresh=1; stamp data caught up
    else stamp "PIPELINE FAILED after a good pull, stopping"; exit 1; fi
  else stamp "no new data, training on the 2026-11-14 snapshots"; fi
fi
if [ $fresh = 1 ]; then
  stamp MLP baseline on new data
  $PY -I scripts/pipeline.py --no-pull --from train --to promote --promote never > $LOG/v2_pipeline_mlp.log 2>&1 || stamp "MLP BASELINE FAILED, continuing"
fi
mlp=$(ls -t model_objects/runs/V6_fliphard_s0_*.pt 2>/dev/null | head -1); mlp=${mlp#model_objects/}; mlp=${mlp%.pt}
NAME=runs/set_V6_fliphard_s0_$(date +%m%d)
stamp training $NAME
$PY -I -u scripts/train_set.py --save-as $NAME --device mps > $LOG/v2_train_set.log 2>&1 || { stamp "SET TRAIN FAILED"; exit 1; }
models=production/current; [ $fresh = 1 ] && [ -n "$mlp" ] && models=$models,$mlp
stamp bench $models,$NAME
$PY -I scripts/interaction_bench.py --models $models,$NAME --name v2_set_vs_mlp --sections lift,picks,multipicks,upgrades,copies --reference current > $LOG/v2_bench.log 2>&1 || stamp "BENCH FAILED"
stamp DONE
