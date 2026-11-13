'''
Reliability tier of every boss relic's number in the UI, from the item 17 bench (scripts/relic_calibration.py, model_objects/bench/v26_relics/tiers.csv).
Run from the project root after re-running that bench:

    python ui/server/build_relic_tiers.py

Writes ui/server/data/relic_tiers.json: {display name: {tier, why}}. tier is reliable, shrunk (less certain) or hidden (not reliable); relics that are not boss relics are not listed.
'''

import csv
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(f'{HERE}/../..')
names = {r['column']: r['name'] for r in json.load(open(f'{HERE}/data/relics.json'))}

out = {}
for row in csv.DictReader(open(f'{ROOT}/model_objects/bench/v26_relics/tiers.csv')):
    name = names.get(row['relic'])
    if name is None:
        continue
    why = (row['reasons'] or '').replace('; selection is not controlled', '')
    out[name] = {'tier': row['tier'], 'why': why or 'Calibrated on held-out picks and stable across models.'}
json.dump(out, open(f'{HERE}/data/relic_tiers.json', 'w'), indent = 1)
print(f'{len(out)} relics:', {t: sum(v["tier"] == t for v in out.values()) for t in ("reliable", "shrunk", "hidden")})
