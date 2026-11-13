'''
Checks scripts/act_bosses.py against the bosses the raw runs log (damage_taken on floor 16, 33, 50 and, at A20, 51) and counts how many runs the seed fills in. Run from the project root:

    python scripts/validate_act_bosses.py [n_zips]

Writes model_objects/bench/v26_bosses/accuracy.csv (act x ascension band x era) and coverage.csv (per ascension band: runs, runs with the act 1 boss logged, runs with a seed).
Set PROCESSES for the number of worker processes (default 4).
'''

import collections
import gzip
import json
import multiprocessing
import os
import sys
from zipfile import ZipFile

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from act_bosses import run_bosses

ROOT = os.getcwd()
ACT_FLOORS = [('act1', 16), ('act2', 33), ('act3', 50), ('act3_second', 51)]

def band(a):
    a = a or 0
    return 'A0' if a == 0 else 'A1-4' if a < 5 else 'A5-19' if a < 20 else 'A20'

def process(blob):
    acc, cov = collections.Counter(), collections.Counter()
    try:
        runs = json.loads(gzip.decompress(blob))
    except Exception:
        return acc, cov
    for r in runs:
        e = r['event']
        if e.get('is_beta') or e.get('is_daily') or e.get('is_endless') or e.get('is_trial'):
            continue
        b = band(e.get('ascension_level'))
        cov[(b, 'runs')] += 1
        logged = {}
        for d in e.get('damage_taken') or []:
            try:
                logged[int(d['floor'])] = d['enemies']
            except (KeyError, TypeError, ValueError):
                continue
        known = logged.get(16)
        cov[(b, 'act1_logged')] += known is not None
        if e.get('seed_played') in (None, '') or e.get('chose_seed'):
            continue
        cov[(b, 'seeded')] += 1
        bosses = run_bosses(e)
        if bosses is None:
            continue
        for act, floor in ACT_FLOORS:
            if act == 'act3_second' and (e.get('ascension_level') or 0) < 20:
                continue
            got = logged.get(floor)
            if got in ('The Guardian', 'Hexaghost', 'Slime Boss', 'Automaton', 'Collector', 'Champ', 'Awakened One', 'Time Eater', 'Donu and Deca'):
                acc[(act, b, str(e.get('build_version'))[:4], 'n')] += 1
                acc[(act, b, str(e.get('build_version'))[:4], 'ok')] += bosses[act] == got
    return acc, cov

if __name__ == '__main__':
    files = sorted(f'{ROOT}/data/raw/{f}' for f in os.listdir(f'{ROOT}/data/raw') if f.endswith('.zip'))
    if len(sys.argv) > 1:
        files = files[:int(sys.argv[1])]
    acc, cov = collections.Counter(), collections.Counter()
    pool = multiprocessing.Pool(int(os.environ.get('PROCESSES', 4)))
    for k, zf in enumerate(files):
        z = ZipFile(zf)
        for a, c in pool.imap_unordered(process, (z.read(n) for n in z.namelist() if 'gz' in n), chunksize = 8):
            acc.update(a); cov.update(c)
        print(f'{k + 1}/{len(files)} zips, {sum(v for k_, v in acc.items() if k_[3] == "n")} logged bosses checked', flush = True)
    pool.close()
    out = f'{ROOT}/model_objects/bench/v26_bosses'
    os.makedirs(out, exist_ok = True)
    rows = collections.defaultdict(dict)
    for (act, b, era, kind), v in acc.items():
        rows[(act, b, era)][kind] = v
    df = pd.DataFrame([{'act': k[0], 'ascension': k[1], 'build_year': k[2], 'checked': v['n'], 'matched': v.get('ok', 0), 'accuracy': v.get('ok', 0) / v['n']} for k, v in sorted(rows.items())])
    df.to_csv(f'{out}/accuracy.csv', index = False)
    tot = df.groupby(['act', 'ascension'])[['checked', 'matched']].sum()
    tot['accuracy'] = tot.matched / tot.checked
    print(tot.to_string(float_format = lambda v: f'{v:.4f}'))
    bands = ['A0', 'A1-4', 'A5-19', 'A20']
    cv = pd.DataFrame([{'ascension': b, 'runs': cov[(b, 'runs')], 'act1_logged': cov[(b, 'act1_logged')], 'seeded': cov[(b, 'seeded')]} for b in bands])
    cv['act1_missing_filled_by_seed'] = cv.seeded - cv.act1_logged.clip(upper = cv.seeded)
    cv.to_csv(f'{out}/coverage.csv', index = False)
    print(cv.to_string(index = False))
    print(f'Written to {out}')
