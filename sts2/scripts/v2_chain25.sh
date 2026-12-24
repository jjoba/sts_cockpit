#!/bin/bash
# 2026-12-04 (revised): finetune/test pool = v0.114.0 only, split blocked by build then date, FOOL is a sixth character, pretrain also gets the finetune-train runs' 4-floor rows (--pre-include-finetune);
# old V9 models cannot be loaded (six-character input), so the ensemble_eval has no old members and V11 is judged per build and per character.
# 2026-12-04: V11 = the V9 architecture and recipe E (pretrain 10 + finetune 1 all floors, d128 L4 attn, survival head, censored abandons, features V9) retrained on the data pulled through 2026-12-04
# (delta files 11-13 to 12-04, boss rules for v0.113.1 / v0.114.0 added, same split parameters as the 12-01 build). Three seeds, then ensemble_eval against the current V9 ensemble members on the NEW test set.
# Nothing is promoted here. About 6 h per seed, one process at a time (restart-with-resume every 2 epochs).
cd "$(dirname "$0")/.."
PY=../sts_cockpit_venv/bin/python; LOG=data/pipeline/logs; R=runs
stamp() { echo "V2CHAIN25 $* $(date '+%m-%d %H:%M')"; }
caffeinate -i -w $$ &
while pgrep -f "scripts/pipeline.py" > /dev/null; do sleep 30; done
stamp "data build finished"
if [ ! -f data/snapshots/enchant2.csv.gz.v11b ]; then
  $PY -I scripts/extract_enchant.py --workers 8 > $LOG/v11_extract_enchant.log 2>&1 || { stamp "extract_enchant FAILED"; exit 1; }
  $PY -I - >> $LOG/v11_extract_enchant.log 2>&1 <<'PYEOF' || { stamp "enchant.csv.gz derive FAILED"; exit 1; }
import pandas as pd
b = pd.read_csv("data/snapshots/enchant2.csv.gz", dtype=str)
b["ench"] = b.ench.map(lambda s: "|".join("~".join(t.split("~")[:3]) for t in s.split("|")))   # the V8 file = the same entries without the amount (checked equal on the 12-01 data)
b.to_csv("data/snapshots/enchant.csv.gz", index=False, compression="gzip")
print("wrote enchant.csv.gz", len(b))
PYEOF
  touch data/snapshots/enchant2.csv.gz.v11b; stamp "enchant sidecars done"
fi
run() {   # name, seed
  local N=$1; local S=$2; local tries=0
  while [ ! -f model_objects/$R/$N.pt ]; do
    tries=$((tries + 1)); [ $tries -gt 16 ] && { stamp "GAVE UP $N"; break; }
    $PY -I -u scripts/train_set.py --save-as $R/$N --device mps --d 128 --layers 4 --pool attn --head survival --features V9 --seed $S --censor-abandons --pre-include-finetune --accum 4 --resume --stop-epoch 2 --pre-epochs 10 >> $LOG/v2_train_$N.log 2>&1
    stamp "$N attempt $tries exit $?"
  done
  stamp "trained $N: $(grep 'finetune (all floors)' $LOG/v2_train_$N.log | cut -c1-140)"
}
for S in 1 0 2; do run set_V11_d128L4attn_surv_pre10_s${S}_1204 $S; done
M=$R/set_V11_d128L4attn_surv_pre10_s0_1204,$R/set_V11_d128L4attn_surv_pre10_s1_1204,$R/set_V11_d128L4attn_surv_pre10_s2_1204
$PY -I scripts/ensemble_eval.py --members $M --name v11_ensemble --device mps > $LOG/v11_ensemble_eval.log 2>&1 && stamp "ensemble_eval done" || stamp "ensemble_eval FAILED"
stamp DONE
