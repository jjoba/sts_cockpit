#!/bin/bash
# 2026-11-24: alpha pretraining data in the v27b layout (same columns and extras as data/training_data_v27b), built for the 4 alpha + 10 finetune transformer run.
# The old alpha folders were deleted, so it is rebuilt from data/raw. Output data/training_data_v27b_alpha/pre_training_alpha (moved into training_data_v27b/ afterwards by the chain script).
cd "$(dirname "$0")/.."
free_gb() { df -g /System/Volumes/Data | awk 'NR==2 {print $4}'; }
echo "ALPHA BUILD START $(date +%H:%M), $(free_gb) GB free"
ALL_FLOORS_A20=1 FINETUNE_MIN_ASCENSION=0 DESTINATIONS=pre_training_alpha TRAINING_DIR=training_data_v27b_alpha NUM_CORES=${NUM_CORES:-4} \
  ${PY:-python3} -u scripts/process_data.py
echo "ALPHA BUILD DONE $(date +%H:%M), $(free_gb) GB free"
