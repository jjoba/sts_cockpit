'''
Neow's Lament (enemies have 1 HP for the first 3 fights) replayed on real runs, with no training. For every A20 held-out run the HP trajectory is replayed twice, as it
happened and with the damage of the run's first three fights removed (a fight against 1 HP enemies costs about 0.01 HP, see early_fight_damage.py), then the model scores the
run's real deck, relics and gold on arriving at the floor after N floors with each of the two HP values. Run from the project root:

    python scripts/lament_replay.py zips=6 model=fnn_v25_alpha_beta_mt_hp_gold_flip_synthetic

Replay rule: the per floor lists give the HP at the end of each floor. The change on a floor is kept as it was logged (damage, healing, rest sites), the damage of the first
three fights is added back on its floors, and HP is capped at max HP, so healing that would overflow is lost. Nothing else changes: the same rooms, the same rewards, the same
play. That is the main assumption (a player with a free HP buffer might play the first floors differently, and a run could take other paths). Runs that died before the horizon
are left out (the logged damage of a fatal fight is cut off at the HP the run had, so how many deaths the saved HP would have prevented cannot be read from the data).

Writes model_objects/bench/lament_replay/summary.csv and ui/server/data/lament.json (what the UI's Neow tab shows for the bonus). Horizons are the number of floors played (3
to 15), so the row is the state on arriving at floor N + 1.
'''

import gzip
import hashlib
import json
import multiprocessing
import os
import random
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from itertools import repeat

from potion_effect import CHARS, EXTRA, N_FEATURES, boot, finetuning_run, predict
from process_data import MAX_REPLAY_RESIDUAL, is_test_run
from run_replay import replay_run
from run_state import run_state

ROOT = os.getcwd()
HORIZONS = [3, 4, 5, 6, 8, 10, 12, 15]  # floors played; the row is on arriving at floor N + 1 (at most 16, so always the act 1 boss head)
BLEND = 0.75  # the UI ranking: 0.75 x log P(next boss) + 0.25 x log P(Heart)
RESIDUAL_HP = 0.0  # HP still lost in a fight against 1 HP enemies, about 0.01 in the data

def lists(e):
    hp, mx = e.get('current_hp_per_floor'), e.get('max_hp_per_floor')
    if not (isinstance(hp, list) and isinstance(mx, list) and len(hp) >= 3 and len(mx) == len(hp)):
        return None
    if not all(isinstance(v, (int, float)) for v in hp + mx):
        return None
    return [float(v) for v in hp], [float(v) for v in mx]

def process_file(args):
    blob, cards, relics = args
    index = {c: i for i, c in enumerate(cards + relics)}
    card_set, relic_set = set(cards), set(relics)
    X, M, R = [], [], []
    for run in json.loads(gzip.decompress(blob)):
        e = run['event']
        try:
            if not finetuning_run(e) or not is_test_run(e['play_id']):
                continue
        except (KeyError, TypeError):
            continue
        ch = str(e.get('character_chosen')).lower()
        fr = e.get('floor_reached')
        l = lists(e)
        fights = sorted(({**d, 'floor': int(d['floor'])} for d in e.get('damage_taken') or [] if isinstance(d, dict) and isinstance(d.get('floor'), (int, float))
                         and isinstance(d.get('damage'), (int, float))), key = lambda d: d['floor'])
        if ch not in CHARS or not isinstance(fr, int) or l is None or not fights:
            continue
        hp, mx = l
        cap = mx[0]
        saved = {}
        for d in fights[:3]:
            saved[d['floor']] = saved.get(d['floor'], 0) + max(0, min(d['damage'], cap) - RESIDUAL_HP)
        # replay: H[k] is HP at the end of floor k + 1 (index k), start of the run is full HP
        start = mx[0]
        cf = []
        prev_f, prev_c = start, start
        for k in range(len(hp)):
            delta = hp[k] - prev_f
            prev_c = min(mx[k], prev_c + delta + saved.get(k + 1, 0))
            prev_f = hp[k]
            cf.append(prev_c)
        run_id = int(hashlib.md5(str(e['play_id']).encode()).hexdigest(), 16) % (2 ** 30)
        died = (not e.get('victory')) and fr <= 16
        replay = None
        for n in HORIZONS:
            f = n + 1
            if len(hp) < f - 1 or min(hp[:f - 1]) <= 0:
                continue
            if replay is None:
                replay = replay_run(e, card_set, relic_set, min(fr, 16), random.Random(e['play_id']))
                if replay is None or replay[1] > MAX_REPLAY_RESIDUAL:
                    replay = False
                else:
                    by_floor = {fl: (deck, rel) for fl, deck, rel in replay[0]}
            if replay is False or f not in by_floor:
                continue
            deck, rel = by_floor[f]
            row = np.zeros(N_FEATURES + len(EXTRA), dtype = np.int8)
            for k, v in deck.items():
                if k in index:
                    row[index[k]] = v
            for r in rel:
                if r in index:
                    row[index[r]] += 1
            row[N_FEATURES - 5] = f
            row[N_FEATURES - 4 + CHARS.index(ch)] = 1
            st = run_state(e, f)
            for j, col in enumerate(EXTRA):
                row[N_FEATURES + j] = st[col]
            m_end, h_f, h_c = mx[f - 2], hp[f - 2], cf[f - 2]
            X.append(row)
            M.append([CHARS.index(ch), n, run_id, int(round(100 * min(max(h_c, 0), m_end) / m_end)), int(row[N_FEATURES]), h_f, h_c, m_end,
                      min(hp[:f - 1]), min(cf[:f - 1]), int(m_end > 0)])
    return X, M, R

if __name__ == '__main__':
    opts = dict(a.split('=', 1) for a in sys.argv[1:])
    model = opts.get('model', 'fnn_v25_alpha_beta_mt_hp_gold_flip_synthetic')
    cards = [l.strip() for l in open(f'{ROOT}/data/master_lists/master_card_list.txt')]
    relics = [l.strip() for l in open(f'{ROOT}/data/master_lists/master_relic_list.txt')]
    files = sorted(f'{ROOT}/data/raw/{f}' for f in os.listdir(f'{ROOT}/data/raw') if f.endswith('.zip'))
    n = int(opts.get('zips', 6))
    files = [files[int(i * len(files) / n)] for i in range(n)]
    Xs, Ms, Rs = [], [], []
    pool = multiprocessing.Pool(max(1, multiprocessing.cpu_count() - 1))
    for k, zf in enumerate(files):
        z = ZipFile(zf)
        for X, M, R in pool.imap_unordered(process_file, zip([z.read(nm) for nm in z.namelist() if 'gz' in nm], repeat(cards), repeat(relics))):
            if X:
                Xs.append(np.stack(X)); Ms.append(np.array(M, dtype = np.float64))
            Rs += R
        print(f'{k + 1}/{len(files)} zips, {sum(len(m) for m in Ms)} rows', flush = True)
    pool.close()
    X, M = np.concatenate(Xs), np.concatenate(Ms)
    # M columns: char, n, run, hp_pct_cf, max_hp, hp_factual, hp_cf, max_hp_end, min_hp_factual, min_hp_cf, ok
    Xc = X.copy()
    Xc[:, N_FEATURES] = M[:, 3].astype(np.int8)  # hp_pct of the replay; max_hp and gold are unchanged
    P0, P1 = predict(model, X), predict(model, Xc)
    lg = lambda p: np.log(np.maximum(p, 1e-9))
    d_heart, d_a1 = P1[:, 4] - P0[:, 4], P1[:, 0] - P0[:, 0]
    rk = BLEND * (lg(P1[:, 0]) - lg(P0[:, 0])) + (1 - BLEND) * (lg(P1[:, 4]) - lg(P0[:, 4]))
    runs = np.unique(M[:, 2], return_inverse = True)[1]
    R = np.array(Rs) if Rs else np.zeros((0, 4))
    out = {'model': model, 'zips': n, 'blend': BLEND, 'note': 'Replay of real A20 held-out runs, see scripts/lament_replay.py', 'characters': {}}
    rows = []
    for c in [None] + list(range(4)):
        name = 'all' if c is None else CHARS[c]
        out['characters'][name] = {}
        for h in HORIZONS:
            sel = (M[:, 1] == h) & ((M[:, 0] == c) if c is not None else True)
            if sel.sum() < 200:
                continue
            g = M[sel, 6] - M[sel, 5]
            low_f, low_c = M[sel, 8] / M[sel, 7] <= 0.2, M[sel, 9] / M[sel, 7] <= 0.2
            rr = runs[sel]
            rec = {'runs': int(sel.sum()), 'hp_saved_mean': float(g.mean()), 'hp_saved_p10': float(np.percentile(g, 10)), 'hp_saved_p50': float(np.percentile(g, 50)),
                   'hp_saved_p90': float(np.percentile(g, 90)), 'share_saved_5plus': float((g >= 5).mean()), 'share_saved_10plus': float((g >= 10).mean()),
                   'hp_factual': float(M[sel, 5].mean()), 'hp_cf': float(M[sel, 6].mean()), 'max_hp': float(M[sel, 7].mean()),
                   'low_hp_share_factual': float(low_f.mean()), 'low_hp_share_cf': float(low_c.mean())}
            for key, v, scale in (('heart_pts', d_heart, 100), ('act1_pts', d_a1, 100), ('rk', rk, 1)):
                est, lo, hi = boot(v[sel], np.ones(sel.sum()), rr[sel] if len(rr) == len(sel) else rr)
                rec[key] = float(est * scale); rec[key + '_lo'] = float(lo * scale); rec[key + '_hi'] = float(hi * scale)
            out['characters'][name][str(h)] = rec
            rows.append({'character': name, 'floors_played': h, **rec})
    os.makedirs(f'{ROOT}/model_objects/bench/lament_replay', exist_ok = True)
    df = pd.DataFrame(rows)
    df.to_csv(f'{ROOT}/model_objects/bench/lament_replay/summary.csv', index = False)
    json.dump(out, open(f'{ROOT}/ui/server/data/lament.json', 'w'), indent = 1)
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40); pd.set_option('display.float_format', lambda v: f'{v:.3f}')
    print(df[df.character == 'all'][['floors_played', 'runs', 'hp_saved_mean', 'hp_saved_p10', 'hp_saved_p50', 'hp_saved_p90', 'share_saved_10plus', 'low_hp_share_factual',
                                     'low_hp_share_cf', 'heart_pts', 'act1_pts', 'rk']].to_string(index = False))
    print(df[df.floors_played == 10][['character', 'runs', 'hp_saved_mean', 'hp_saved_p50', 'heart_pts', 'act1_pts', 'rk']].to_string(index = False))
