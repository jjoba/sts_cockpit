'''
How much HP do A20 runs lose in their first fights, and how much of it is still missing a few floors later? Sizes the "enemies have 1 HP for the first 3 fights" Neow bonus
(Neow's Lament) from the raw runs, with no model involved. Run from the project root:

    python scripts/early_fight_damage.py zips=6

Runs are selected like the finetuning destination of process_data.py (A20, post Watcher, not beta, not modded; every run, not only the test split, since no model is used).
Per character: damage taken in each of the first three fights (damage_taken, ordered by floor), the share of runs that die inside them, how many of those fights end on
turn 1, and the HP deficit (max HP minus HP) on arriving at floors 5, 8 and 11, with the slope of that deficit on the damage taken in the first three fights, which is the
share of early damage that is still missing later (rest sites, Burning Blood and other healing wipe out the rest). Writes model_objects/bench/early_fight_damage/*.csv.
'''

import gzip
import json
import multiprocessing
import os
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from process_data import is_modded

ROOT = os.getcwd()
CHARS = ['ironclad', 'the_silent', 'defect', 'watcher']
ARRIVE = [5, 7, 9, 12]

def finetuning_run(e):
    return (not e.get('is_trial') and not e.get('is_daily') and not e.get('chose_seed') and e.get('timestamp', 0) >= 1593576000
            and e.get('is_beta') is False and 'character_chosen' in e and not e.get('is_endless') and e.get('ascension_level', 0) >= 20 and not is_modded(e))

def at_floor(values, floor):
    # Value on arriving at floor: the lists hold the value at the end of each floor (see run_state.py), so arriving at floor f is entry f - 2
    if not isinstance(values, list) or floor < 2 or len(values) < floor - 1:
        return None
    v = values[floor - 2]
    return v if isinstance(v, (int, float)) else None

def process_file(blob):
    rows = []
    for run in json.loads(gzip.decompress(blob)):
        e = run['event']
        try:
            if not finetuning_run(e):
                continue
        except (KeyError, TypeError):
            continue
        ch = str(e.get('character_chosen')).lower()
        # Older runs store these numbers as floats (11.0), so any number counts
        fights = sorted(({**d, 'floor': int(d['floor'])} for d in e.get('damage_taken') or [] if isinstance(d, dict) and isinstance(d.get('floor'), (int, float))
                         and isinstance(d.get('damage'), (int, float))), key = lambda d: d['floor'])
        if ch not in CHARS or not fights or not isinstance(e.get('floor_reached'), int):
            continue
        first = fights[:3]
        mx0 = (e.get('max_hp_per_floor') or [None])[0] if isinstance(e.get('max_hp_per_floor'), list) else None
        # a few runs log absurd damage (a number far above any max HP): cap each fight at the starting max HP
        for d in first:
            d['damage'] = min(d['damage'], mx0 or 100)
        row = {'char': ch, 'n_fights': len(first), 'last_floor': first[-1]['floor'], 'early': sum(d['damage'] for d in first), 'died_early': int(not e.get('victory') and len(fights) <= 3 and e['floor_reached'] <= first[-1]['floor']),
               'max_hp': (e.get('max_hp_per_floor') or [None])[0] if isinstance(e.get('max_hp_per_floor'), list) else None}
        for i in range(3):
            row[f'd{i + 1}'] = first[i]['damage'] if i < len(first) else np.nan
            row[f't{i + 1}'] = first[i].get('turns') if i < len(first) else np.nan
        for f in ARRIVE:
            hp, mx = at_floor(e.get('current_hp_per_floor'), f), at_floor(e.get('max_hp_per_floor'), f)
            # only runs whose first three fights are over on arriving at f, so all the early damage is already taken
            row[f'deficit{f}'] = mx - hp if hp is not None and mx is not None and first[-1]['floor'] < f else np.nan
        rows.append(row)
    return rows

def slope(y, x, runs_idx, B = 300):
    # OLS slope of y on x with a bootstrap interval over rows (rows here are runs)
    ok = ~np.isnan(y) & ~np.isnan(x)
    y, x = y[ok], x[ok]
    xm, ym = x - x.mean(), y - y.mean()
    est = (xm * ym).sum() / (xm * xm).sum()
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(x), size = (B, len(x)))
    xs, ys = x[idx], y[idx]
    xs, ys = xs - xs.mean(1, keepdims = True), ys - ys.mean(1, keepdims = True)
    s = (xs * ys).sum(1) / (xs * xs).sum(1)
    return est, np.percentile(s, 2.5), np.percentile(s, 97.5), int(ok.sum())

if __name__ == '__main__':
    opts = dict(a.split('=', 1) for a in sys.argv[1:])
    files = sorted(f'{ROOT}/data/raw/{f}' for f in os.listdir(f'{ROOT}/data/raw') if f.endswith('.zip'))
    n = int(opts.get('zips', 6))
    files = [files[int(i * len(files) / n)] for i in range(n)]
    rows = []
    pool = multiprocessing.Pool(max(1, multiprocessing.cpu_count() - 1))
    for k, zf in enumerate(files):
        z = ZipFile(zf)
        for r in pool.imap_unordered(process_file, [z.read(nm) for nm in z.namelist() if 'gz' in nm]):
            rows += r
        print(f'{k + 1}/{len(files)} zips, {len(rows)} runs', flush = True)
    pool.close()
    df = pd.DataFrame(rows)
    out_dir = f'{ROOT}/model_objects/bench/early_fight_damage'
    os.makedirs(out_dir, exist_ok = True)
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40); pd.set_option('display.float_format', lambda v: f'{v:.2f}')

    full = df[df.n_fights == 3]
    summary = []
    for ch in CHARS + ['all']:
        d = full if ch == 'all' else full[full.char == ch]
        everyone = df if ch == 'all' else df[df.char == ch]
        row = {'character': ch, 'runs_with_3_fights': len(d), 'runs': len(everyone), 'died_within_first_3_fights_pct': 100 * everyone.died_early.mean(),
               'max_hp': d.max_hp.mean(), 'early_damage_mean': d.early.mean(), 'early_damage_median': d.early.median(), 'early_damage_p90': d.early.quantile(0.9),
               'early_damage_pct_of_max_hp': 100 * (d.early / d.max_hp).mean(), 'fight1': d.d1.mean(), 'fight2': d.d2.mean(), 'fight3': d.d3.mean(),
               'fights_ending_turn1_pct': 100 * np.nanmean(np.concatenate([(d[f't{i}'] <= 1).to_numpy() for i in (1, 2, 3)])),
               'damage_in_turn1_fights': np.nanmean(np.concatenate([d[f'd{i}'].to_numpy()[(d[f't{i}'] <= 1).to_numpy()] for i in (1, 2, 3)]))}
        row['floor_of_third_fight'] = d.last_floor.mean()
        for f in ARRIVE:
            row[f'deficit_floor{f}'] = d[f'deficit{f}'].mean()
            row[f'runs_at_floor{f}'] = int(d[f'deficit{f}'].notna().sum())
            est, lo, hi, m = slope(d[f'deficit{f}'].to_numpy(), d.early.to_numpy(), None)
            row[f'still_missing_floor{f}_share'] = est
            row[f'still_missing_floor{f}_lo'] = lo
            row[f'still_missing_floor{f}_hi'] = hi
        summary.append(row)
    s = pd.DataFrame(summary)
    s.to_csv(f'{out_dir}/early_fight_damage.csv', index = False)
    df.to_csv(f'{out_dir}/runs.csv.gz', index = False)
    print(s.set_index('character').T.to_string())
