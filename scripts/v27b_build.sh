#!/bin/bash
# 2026-11-16: v27b data = v27 (every A20 floor, flagged in the pool file) PLUS K=3 floors for every run below A20 (one floor from each third of the run, flagged in the pool file),
# so the training loop resamples lower ascension floors every epoch (epoch_floor_rate) instead of repeating one fixed floor of 12.7M runs. Output: data/training_data_v27b.
# Needs about 60 GB (train.bin about 55 GB + test.bin 4.7 GB) and the build writes chunks first, so it waits until MIN_FREE_GB (default 75) are free before starting.
#   scripts/v27b_build.sh             then train with  data_dir_name=training_data_v27b epoch_floor_rate=0.25  (scripts/v27_control_queue.sh, D=training_data_v27b)
cd "$(dirname "$0")/.."
MIN_FREE_GB=${MIN_FREE_GB:-75}
free_gb() { df -g /System/Volumes/Data | awk 'NR==2 {print $4}'; }
until [ "$(free_gb)" -ge "$MIN_FREE_GB" ]; do echo "waiting for disk: $(free_gb) GB free, need $MIN_FREE_GB ($(date +%H:%M))"; sleep 120; done
echo "BUILD START $(date +%H:%M), $(free_gb) GB free"
ALL_FLOORS_A20=1 FINETUNE_MIN_ASCENSION=0 DESTINATIONS=finetuning LOWER_ASC_FLOORS=3 LOWER_ASC_POOL=1 LOWER_ASC_SPREAD=1 TRAINING_DIR=training_data_v27b NUM_CORES=${NUM_CORES:-6} \
  ${PY:-sts_cockpit_venv/bin/python} -u scripts/process_data.py
echo "BUILD DONE $(date +%H:%M), $(free_gb) GB free"
