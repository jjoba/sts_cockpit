'''
Experiment (no training): how are potions picked up by a run associated with its outcome, once deck, relics, HP and gold are accounted for?
Potions are not a model input (item 13 of outstanding_experiments.md), so the trained model's prediction is "the outcome expected without knowing the potions". If runs
with more potions beat that prediction, the gap is what the potions are associated with. Run from the project root:

    python scripts/potion_effect.py extract zips=8        # builds the rows (A20 held-out runs, like extract_pick_decisions.py), a few GB less than that script
    python scripts/potion_effect.py analyze model=fnn_v25_alpha_beta_mt_hp_gold_flip_synthetic

extract writes data/bench/potions_X.npy (int8: the 929 feature columns and hp_pct, max_hp, gold_25) and potions_M.npy (int32, see META) and
analyze writes tables to model_objects/bench/potions_<model>/ and prints a summary. Rows are sampled floors of A20 test split runs, up to ROWS_PER_RUN per run.

What the analysis does, all on held-out runs (the model never trained on them):
  1. Residual (observed - predicted) of the next boss head and of the Heart head, by character, act and number of potions picked up before the row's floor.
  2. The same as a slope per extra potion inside (character, floor) cells, so every comparison is between runs alive at the same floor. Slopes use picked-up potions and,
     as the luck version, potions that spawned (potions_floor_spawned, a drop roll the player does not choose); with and without the model adjustment.
  3. Neow: runs that took THREE_SMALL_POTIONS against other Neow bonuses, and runs with a lucky start (3 or more potions picked up in the first 5 floors).
Intervals are bootstrap intervals over runs (rows of one run are not independent). Rows of runs with Sozu (no potions) are left out.
'''

import gzip
import hashlib
import json
import multiprocessing
import os
import random
import sys
from itertools import repeat
from zipfile import ZipFile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from name_utils import clean_relics
from process_data import MAX_REPLAY_RESIDUAL, is_modded, is_test_run, run_labels
from run_replay import replay_run
from run_state import EXTRA_GROUPS, run_state

ROOT = os.getcwd()
N_FEATURES = 929
EXTRA = ['hp_pct', 'max_hp', 'gold_25']
ROWS_PER_RUN = int(os.environ.get('ROWS_PER_RUN', 8))
CHARS = ['defect', 'ironclad', 'the_silent', 'watcher']
BOSS_FLOORS = [16, 33, 50]
NEOW = ['NONE', 'THREE_ENEMY_KILL', 'BOSS_RELIC', 'RANDOM_COMMON_RELIC', 'ONE_RARE_RELIC', 'TEN_PERCENT_HP_BONUS', 'THREE_RARE_CARDS', 'ONE_RANDOM_RARE_CARD', 'TWO_FIFTY_GOLD',
        'THREE_SMALL_POTIONS', 'HUNDRED_GOLD', 'REMOVE_CARD', 'UPGRADE_CARD', 'TRANSFORM_CARD', 'RANDOM_COLORLESS', 'RANDOM_COLORLESS_2', 'REMOVE_TWO', 'TRANSFORM_TWO_CARDS',
        'TWENTY_PERCENT_HP_BONUS', 'THREE_CARDS', 'OTHER']
# Columns of the metadata array
META = ['floor', 'char', 'run', 'picked', 'spawned', 'used', 'picked_early', 'neow', 'sozu', 'belt', 'l_act1', 'l_act2', 'l_act3', 'l_second', 'l_heart']
MI = {c: i for i, c in enumerate(META)}

def finetuning_run(e):
    # Same routing as process_data.process_runs for the finetuning destination
    return (not e.get('is_trial') and not e.get('is_daily') and not e.get('chose_seed') and e.get('timestamp', 0) >= 1593576000
            and e.get('is_beta') is False and 'character_chosen' in e and not e.get('is_endless') and e.get('ascension_level', 0) >= 20 and not is_modded(e))

def floors_of(items):
    # potions_obtained is a list of {floor, key}, the other two are plain lists of floors
    return [x['floor'] if isinstance(x, dict) else x for x in items or [] if isinstance(x, (dict, int))]

def process_file(args):
    blob, cards, relics = args
    index = {c: i for i, c in enumerate(cards + relics)}
    card_set, relic_set = set(cards), set(relics)
    X, M = [], []
    for run in json.loads(gzip.decompress(blob)):
        e = run['event']
        try:
            if not finetuning_run(e) or not is_test_run(e['play_id']):
                continue
        except (KeyError, TypeError):
            continue
        floor_reached = e.get('floor_reached')
        ch = str(e.get('character_chosen')).lower()
        if not isinstance(floor_reached, int) or ch not in CHARS:
            continue
        rng = random.Random(e['play_id'])
        replay = replay_run(e, card_set, relic_set, floor_reached, random.Random(e['play_id']))
        if replay is None or replay[1] > MAX_REPLAY_RESIDUAL:
            continue
        by_floor = {floor: (deck, rel) for floor, deck, rel in replay[0]}
        picked, spawned, used = floors_of(e.get('potions_obtained')), floors_of(e.get('potions_floor_spawned')), floors_of(e.get('potions_floor_usage'))
        neow = e.get('neow_bonus')
        neow_i = NEOW.index(neow) if neow in NEOW else NEOW.index('OTHER') if neow else 0
        run_id = int(hashlib.md5(str(e['play_id']).encode()).hexdigest(), 16) % (2 ** 30)
        floors = [f for f in sorted(by_floor) if 2 <= f <= floor_reached]
        for f in sorted(rng.sample(floors, min(ROWS_PER_RUN, len(floors)))):
            deck, rel = by_floor[f]
            row = np.zeros(N_FEATURES + len(EXTRA), dtype = np.int8)
            for k, v in deck.items():
                if k in index:
                    row[index[k]] = v
            for r in rel:
                if r in index:
                    row[index[r]] += 1
            row[N_FEATURES - 5] = min(f, 127)
            row[N_FEATURES - 4 + CHARS.index(ch)] = 1
            st = run_state(e, f)
            for j, col in enumerate(EXTRA):
                row[N_FEATURES + j] = st[col]
            labels = run_labels(e, f)
            X.append(row)
            M.append([f, CHARS.index(ch), run_id, sum(x < f for x in picked), sum(x < f for x in spawned), sum(x < f for x in used), sum(x <= 5 for x in picked) if f > 5 else -1,
                      neow_i, int('sozu' in rel), int('potionbelt' in rel)] + labels)
    return X, M

def extract(argv):
    opts = dict(a.split('=', 1) for a in argv)
    cards = [l.strip() for l in open(f'{ROOT}/data/master_lists/master_card_list.txt')]
    relics = [l.strip() for l in open(f'{ROOT}/data/master_lists/master_relic_list.txt')]
    files = sorted(f'{ROOT}/data/raw/{f}' for f in os.listdir(f'{ROOT}/data/raw') if f.endswith('.zip'))
    n = int(opts.get('zips', len(files)))
    files = [files[int(i * len(files) / n)] for i in range(n)] # evenly spread over the time order of the dump
    Xs, Ms = [], []
    pool = multiprocessing.Pool(max(1, multiprocessing.cpu_count() - 1))
    for k, zf in enumerate(files):
        z = ZipFile(zf)
        blobs = [z.read(nm) for nm in z.namelist() if 'gz' in nm]
        for X, M in pool.imap_unordered(process_file, zip(blobs, repeat(cards), repeat(relics))):
            if X:
                Xs.append(np.stack(X)); Ms.append(np.array(M, dtype = np.int32))
        print(f'{k + 1}/{len(files)} zips, {sum(len(m) for m in Ms)} rows', flush = True)
    pool.close()
    X, M = np.concatenate(Xs), np.concatenate(Ms)
    os.makedirs(f'{ROOT}/data/bench', exist_ok = True)
    np.save(f'{ROOT}/data/bench/potions_X.npy', X)
    np.save(f'{ROOT}/data/bench/potions_M.npy', M)
    print('saved', X.shape, M.shape, 'runs', len(np.unique(M[:, MI['run']])))

############### ANALYSIS ##############

def predict(name, X):
    # Probabilities of all five heads of a saved model (the forward pass of interaction_bench.Net, with every head)
    import torch
    device = 'mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu'
    sd = torch.jit.load(f'{ROOT}/model_objects/production/{name}.pth', map_location = 'cpu').state_dict()
    base_idx = sd['base_idx'].to(device) if 'base_idx' in sd else None
    up_idx = sd['up_idx'].to(device) if 'up_idx' in sd else None
    cfg = json.load(open(f'{ROOT}/model_objects/dev/{name}/config.json'))['config']
    extras = [c for g in cfg.get('extra_features', []) for c in EXTRA_GROUPS[g]]
    assert extras == EXTRA[:len(extras)], f'{name} needs inputs {extras}, this script builds {EXTRA}'
    scale = sd['input_scale'].to(device) if 'input_scale' in sd else None
    cap = sd['input_cap'].to(device) if 'input_cap' in sd else None
    sd = {k: v for k, v in sd.items() if k.startswith('linear_relu_stack')}
    keys = sorted({k.rsplit('.', 1)[0] for k in sd}, key = lambda s: int(s.split('.')[-1]))
    layers = [(sd[k + '.weight'].to(device), sd[k + '.bias'].to(device)) for k in keys]
    cols = torch.tensor(list(range(N_FEATURES + len(extras))), device = device)
    out = []
    with torch.no_grad():
        for i in range(0, len(X), 100000):
            x = torch.as_tensor(X[i:i + 100000], dtype = torch.float32).to(device).index_select(1, cols)
            if scale is not None:
                x = x * scale
            if base_idx is not None:
                x = x.index_add(1, base_idx, x.index_select(1, up_idx))
                if cap is not None:
                    x = torch.minimum(x, cap)
            for j, (W, b) in enumerate(layers):
                x = x @ W.T + b
                if j < len(layers) - 1:
                    x = torch.relu(x)
            out.append(torch.sigmoid(x.float()).cpu())
    return torch.cat(out).numpy().astype(np.float64)

def boot(num, den, runs, B = 400, seed = 0):
    # Ratio sum(num) / sum(den) and a bootstrap interval resampling whole runs. runs = integer run index of every row
    rng = np.random.default_rng(seed)
    n_run = runs.max() + 1
    N, D = np.bincount(runs, weights = num, minlength = n_run), np.bincount(runs, weights = den, minlength = n_run)
    est = N.sum() / D.sum() if D.sum() else np.nan
    if D.sum() == 0:
        return est, np.nan, np.nan
    keep = np.flatnonzero((N != 0) | (D != 0))
    idx = rng.integers(0, len(keep), size = (B, len(keep)))
    samples = N[keep][idx].sum(1) / np.maximum(D[keep][idx].sum(1), 1e-12)
    return est, np.percentile(samples, 2.5), np.percentile(samples, 97.5)

def demean(v, cell):
    # v minus its mean within the cell
    s = pd.Series(v).groupby(cell).transform('mean').to_numpy()
    return v - s

def analyze(argv):
    opts = dict(a.split('=', 1) for a in argv)
    name = opts.get('model', 'fnn_v25_alpha_beta_mt_hp_gold_flip_synthetic')
    X, M = np.load(f'{ROOT}/data/bench/potions_X.npy'), np.load(f'{ROOT}/data/bench/potions_M.npy')
    out_dir = f'{ROOT}/model_objects/bench/potions_{name}'
    os.makedirs(out_dir, exist_ok = True)
    keep = M[:, MI['sozu']] == 0
    X, M = X[keep], M[keep]
    P = predict(name, X)
    f, ch = M[:, MI['floor']], M[:, MI['char']]
    runs = np.unique(M[:, MI['run']], return_inverse = True)[1]
    band = np.where(f <= 16, 1, np.where(f <= 33, 2, np.where(f <= 50, 3, 0)))
    nxt = np.where(band >= 1, band - 1, -1)  # head of the next boss: act 1, 2, 3
    ok = band >= 1
    y_next = np.where(ok, M[np.arange(len(M)), MI['l_act1'] + np.maximum(nxt, 0)], -1)
    p_next = np.where(ok, P[np.arange(len(P)), np.maximum(nxt, 0)], np.nan)
    y_heart, p_heart = M[:, MI['l_heart']], P[:, 4]
    picked, spawned = M[:, MI['picked']], M[:, MI['spawned']]
    # Heads of the model: 0 act 1, 1 act 2, 2 act 3, 3 act 3 second, 4 Heart
    print(f'{len(M)} rows, {len(np.unique(runs))} runs, model {name}')
    rows = []
    targets = {'next_boss': (y_next, p_next), 'heart': (y_heart, p_heart)}

    # 1. residual by character, act and number of potions picked up
    for tname, (y, p) in targets.items():
        valid = (y >= 0) & ~np.isnan(p) if tname == 'next_boss' else (y >= 0)
        for c in [None] + list(range(4)):
            for b in [None, 1, 2, 3]:
                for k in range(4):
                    sel = valid & (np.minimum(picked, 3) == k) & ((ch == c) if c is not None else True) & ((band == b) if b is not None else (band >= 1))
                    if sel.sum() < 200:
                        continue
                    res = y[sel] - p[sel]
                    est, lo, hi = boot(res, np.ones(sel.sum()), runs[sel])
                    rows.append({'target': tname, 'character': 'all' if c is None else CHARS[c], 'act': 'all' if b is None else b, 'potions_picked': k if k < 3 else '3+', 'rows': int(sel.sum()),
                                 'runs': int(len(np.unique(runs[sel]))), 'observed': float(y[sel].mean()), 'predicted': float(p[sel].mean()), 'residual': est, 'lo': lo, 'hi': hi})
    t1 = pd.DataFrame(rows)
    t1.to_csv(f'{out_dir}/residual_by_potions.csv', index = False)

    # 2. slope per extra potion inside (character, floor) cells: raw outcome and model residual, with picked up and spawned counts
    rows = []
    for tname, (y, p) in targets.items():
        valid = (y >= 0) & ~np.isnan(p) if tname == 'next_boss' else (y >= 0)
        for exposure_name, z in (('picked', picked), ('spawned', spawned)):
            for cname, y_used in (('raw outcome', y.astype(float)), ('model residual', y - p)):
                for c in [None] + list(range(4)):
                    for b in [None, 1, 2, 3]:
                        sel = valid & ((ch == c) if c is not None else True) & ((band == b) if b is not None else (band >= 1))
                        if sel.sum() < 2000:
                            continue
                        cell = f[sel] * 4 + ch[sel]
                        zz, yy = demean(z[sel].astype(float), cell), demean(y_used[sel], cell)
                        est, lo, hi = boot(zz * yy, zz * zz, runs[sel])
                        rows.append({'target': tname, 'exposure': exposure_name, 'outcome': cname, 'character': 'all' if c is None else CHARS[c], 'act': 'all' if b is None else b,
                                     'rows': int(sel.sum()), 'runs': int(len(np.unique(runs[sel]))), 'points_per_potion': 100 * est, 'lo': 100 * lo, 'hi': 100 * hi})
    t2 = pd.DataFrame(rows)
    t2.to_csv(f'{out_dir}/slope_per_potion.csv', index = False)

    # 3. Neow: the potions bonus against the other bonuses (rows from floors 2 to 16, act 1 boss head), and a lucky start against none
    rows = []
    y, p = y_next, p_next
    early = (f >= 2) & (f <= 16) & (y >= 0)
    groups = {'THREE_SMALL_POTIONS': M[:, MI['neow']] == NEOW.index('THREE_SMALL_POTIONS'),
              'other bonuses': (M[:, MI['neow']] != NEOW.index('THREE_SMALL_POTIONS')) & (M[:, MI['neow']] != 0),
              'HUNDRED_GOLD / TEN_PERCENT_HP_BONUS / THREE_ENEMY_KILL / RANDOM_COMMON_RELIC': np.isin(M[:, MI['neow']], [NEOW.index(n) for n in ['HUNDRED_GOLD', 'TEN_PERCENT_HP_BONUS', 'THREE_ENEMY_KILL', 'RANDOM_COMMON_RELIC']]),
              'lucky start (3+ potions picked in floors 1-5)': (M[:, MI['picked_early']] >= 3) & (f >= 6) & (f <= 16) & (y >= 0),
              'no potion picked in floors 1-5': (M[:, MI['picked_early']] == 0) & (f >= 6) & (f <= 16) & (y >= 0)}
    for g, mask in groups.items():
        sel = mask & early
        if sel.sum() < 50:
            rows.append({'group': g, 'rows': int(sel.sum()), 'note': 'too few rows'})
            continue
        res = y[sel] - p[sel]
        est, lo, hi = boot(res, np.ones(sel.sum()), runs[sel])
        rows.append({'group': g, 'rows': int(sel.sum()), 'runs': int(len(np.unique(runs[sel]))), 'observed': float(y[sel].mean()), 'predicted': float(p[sel].mean()), 'residual': est, 'lo': lo, 'hi': hi})
    t3 = pd.DataFrame(rows)
    t3.to_csv(f'{out_dir}/neow_and_early_luck.csv', index = False)

    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30); pd.set_option('display.float_format', lambda v: f'{v:.4f}')
    print('\nSlope per extra potion, percentage points (all characters and acts, then by act):')
    print(t2[(t2.character == 'all')].sort_values(['target', 'exposure', 'outcome', 'act']).to_string(index = False))
    print('\nResidual (observed - predicted), all characters, by potions picked up:')
    print(t1[(t1.character == 'all') & (t1.act == 'all')].to_string(index = False))
    print('\nNeow and early luck (act 1 boss head, floors 2 to 16):')
    print(t3.to_string(index = False))

if __name__ == '__main__':
    if len(sys.argv) < 2 or sys.argv[1] not in ('extract', 'analyze'):
        raise SystemExit(__doc__)
    {'extract': extract, 'analyze': analyze}[sys.argv[1]](sys.argv[2:])
