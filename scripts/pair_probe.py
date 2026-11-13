'''
Offline probe for combo credit (v26 plan, step 0d). Question: does a model that adds learned pair (or triple) terms on top of a trained network predict held-out
Heart kills better, i.e. does the network miss card combinations a pairwise branch could pick up?

Method: the network's Heart logit (cached by interaction_bench.py) is a fixed offset. Per character, on decks from floor 20 on, a logistic regression with that
offset and ridge-penalized "all cards held" terms is fit on training rows and scored on the A20 test rows. Term sets:
  pairs     all pairs of the character's 80 most common cards with enough joint rows
  triples   all triples of its 30 most common cards with enough joint rows
  listed    only the combos listed in interaction_combos.py (pairs and triples, relics included)
Controls: null = the same fit with the term columns shuffled across rows (should give nothing); "fit on test 60%" = fit on the first 60% of the test file (cut by
runs, the file is ordered by run) and scored on the last 40%, which avoids the offset being fit on rows the network trained on.
Noise: the gain is also reported per block of 10 contiguous test blocks (mean and standard error).
Run from the project root, under nice: MODEL=<production model name> nice python scripts/pair_probe.py
'''
import glob
import itertools
import json
import os
import sys
import time

os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.optimize import minimize

ROOT = os.getcwd()
sys.path.insert(0, f'{ROOT}/scripts')
from interaction_combos import COMBOS

MODEL = os.environ.get('MODEL', 'fnn_v26_ft_mt_hp_gold_boss_asc_a0_hc6_b64_ep20')
DATA = os.environ.get('DATA', 'training_data_v26_asc_a20')
OUT = os.environ.get('OUT', f'{ROOT}/model_objects/bench/pair_probe')
MIN_FLOOR = 20
N_PAIR_CARDS, N_TRIPLE_CARDS = 80, 30
MIN_SUPPORT = 2000
LAMBDAS = [30.0, 300.0, 3000.0]
CHARS = ['defect', 'ironclad', 'the_silent', 'watcher']

CARDS = [l.strip() for l in open(f'{ROOT}/data/master_lists/master_card_list.txt')]
RELICS = [l.strip() for l in open(f'{ROOT}/data/master_lists/master_relic_list.txt')]
NAMES = CARDS + RELICS + ['floor'] + CHARS
IDX = {n: i for i, n in enumerate(NAMES)}
N_FEATURES = len(NAMES)
layout = json.load(open(f'{ROOT}/data/{DATA}/layout.json'))
N_COLS = N_FEATURES + len(layout['extra_cols']) + 5
FLOOR = IDX['floor']
CARDS_SET = {n for n in CARDS if not n.endswith('_u')}
sigmoid = lambda z: 1 / (1 + np.exp(-z))

def open_split(split):
    return np.memmap(f'{ROOT}/data/{DATA}/finetuning/{split}/{split}.bin', dtype = np.int8, mode = 'r').reshape(-1, N_COLS)

def held(rows, name):
    # An item is held when its plain or upgraded column is
    h = rows[:, IDX[name]] > 0
    if name + '_u' in IDX:
        h = h | (rows[:, IDX[name + '_u']] > 0)
    return h

def load_logits(split):
    files = sorted(glob.glob(f'{ROOT}/data/bench/cache_{DATA}/{split}_{MODEL}_[0-9]*.npy'), key = os.path.getmtime)
    if not files:
        raise SystemExit(f'no cached {split} logits for {MODEL}; run interaction_bench.py first')
    return np.load(files[-1]).astype(np.float64)

def read_split(split, logits, wanted):
    '''Rows from MIN_FLOOR on: character id, label, offset, position in the file and held matrix (bool, rows x len(wanted))'''
    d = open_split(split)
    n = len(d)
    assert len(logits) == n, (split, len(logits), n)
    char, y, off, pos, H = [], [], [], [], []
    for i in range(0, n, 500000):
        r = np.asarray(d[i:i + 500000])
        keep = r[:, FLOOR] >= MIN_FLOOR
        r = r[keep]
        char.append(r[:, [IDX[c] for c in CHARS]].argmax(1).astype(np.int8))
        y.append(r[:, -1].astype(np.int8))
        off.append(logits[i:i + 500000][keep])
        pos.append(np.flatnonzero(keep) + i)
        H.append(np.stack([held(r, w) for w in wanted], 1))
    return {'char': np.concatenate(char), 'y': np.concatenate(y), 'off': np.concatenate(off), 'pos': np.concatenate(pos), 'H': np.concatenate(H)}

def log_loss(y, z):
    return float(np.mean(np.logaddexp(0, z) - y * z))

def term_matrix(H, terms):
    # Sparse rows x terms indicator, a term is a tuple of column positions of H that must all be held
    cols, rows_ = [], []
    for t, cs in enumerate(terms):
        m = H[:, cs[0]].copy()
        for c in cs[1:]:
            m &= H[:, c]
        r = np.flatnonzero(m)
        rows_.append(r)
        cols.append(np.full(len(r), t, np.int32))
    rows_, cols = np.concatenate(rows_), np.concatenate(cols)
    return sp.csr_matrix((np.ones(len(rows_), np.float32), (rows_, cols)), shape = (len(H), len(terms)))

def fit(P, y, off, lam, maxiter = 60):
    # Ridge logistic regression of y on the terms with a fixed offset (sum loss, penalty lam / 2 * |w|^2, so lam is in units of rows)
    PT = P.T.tocsr()
    def f(w):
        z = off + P @ w
        loss = np.sum(np.logaddexp(0, z) - y * z) + lam / 2 * w @ w
        return loss, PT @ (sigmoid(z) - y) + lam * w
    return minimize(f, np.zeros(P.shape[1]), jac = True, method = 'L-BFGS-B', options = {'maxiter': maxiter}).x

def common_cards(n_rows = 1500000):
    # Per character, its most common cards (names, most common first) among decks from MIN_FLOOR on in the first rows of the training file
    r = np.asarray(open_split('train')[:n_rows])
    r = r[r[:, FLOOR] >= MIN_FLOOR]
    out = []
    for c in CHARS:
        rc = r[r[:, IDX[c]] == 1]
        freq = {n: held(rc, n).mean() for n in sorted(CARDS_SET)}
        out.append(sorted(freq, key = lambda n: -freq[n])[:N_PAIR_CARDS])
    return out

def choose_terms(H, wanted, kind, listed_terms, top_names):
    if kind == 'listed':
        return listed_terms
    k, size = (N_PAIR_CARDS, 2) if kind == 'pairs' else (N_TRIPLE_CARDS, 3)
    order = [wanted.index(n) for n in top_names[:k]]
    need = MIN_SUPPORT if kind == 'pairs' else MIN_SUPPORT / 2
    return [t for t in itertools.combinations(sorted(order), size) if np.all(H[:, t], 1).sum() >= need]

def run_character(c, tr, te, wanted, kind, listed_by_char, top_by_char):
    mt, me = tr['char'] == c, te['char'] == c
    Htr, Hte = tr['H'][mt], te['H'][me]
    terms = choose_terms(Htr, wanted, kind, listed_by_char.get(c, []), top_by_char[c])
    if len(terms) == 0:
        return None
    Ptr, Pte = term_matrix(Htr, terms), term_matrix(Hte, terms)
    ytr, otr = tr['y'][mt].astype(np.float64), tr['off'][mt]
    yte, ote = te['y'][me].astype(np.float64), te['off'][me]
    # Lambda from the last 20% of the character's training rows (contiguous, so whole runs)
    cut = int(len(ytr) * 0.8)
    best = None
    for lam in LAMBDAS:
        w = fit(Ptr[:cut], ytr[:cut], otr[:cut], lam)
        g = log_loss(ytr[cut:], otr[cut:]) - log_loss(ytr[cut:], otr[cut:] + Ptr[cut:] @ w)
        if best is None or g > best[0]:
            best = (g, lam)
    lam = best[1]
    perm = np.random.default_rng(0).permutation(len(ytr))
    ct = int(len(yte) * 0.6)
    return {'terms': terms, 'lam': lam, 'w': fit(Ptr, ytr, otr, lam), 'wn': fit(Ptr[perm], ytr, otr, lam), 'ws': fit(Pte[:ct], yte[:ct], ote[:ct], lam), 'ct': ct,
            'Pte': Pte, 'yte': yte, 'ote': ote, 'pos': te['pos'][me], 'val_gain': best[0]}

def gains(res_list, key):
    # Offset-only log loss minus with-terms log loss on the pooled test rows, and over 10 contiguous blocks of the test file
    pos, base, new, y = [], [], [], []
    for r in res_list:
        sl = slice(r['ct'], None) if key == 'ws' else slice(0, None)
        pos.append(r['pos'][sl]); base.append(r['ote'][sl]); new.append(r['ote'][sl] + r['Pte'][sl] @ r[key]); y.append(r['yte'][sl])
    pos, base, new, y = (np.concatenate(a) for a in (pos, base, new, y))
    edges = np.linspace(pos.min(), pos.max() + 1, 11).astype(int)
    per = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (pos >= a) & (pos < b)
        per.append(log_loss(y[m], base[m]) - log_loss(y[m], new[m]))
    return log_loss(y, base) - log_loss(y, new), float(np.mean(per)), float(np.std(per, ddof = 1) / np.sqrt(len(per))), log_loss(y, base), len(y)

if __name__ == '__main__':
    os.makedirs(OUT, exist_ok = True)
    t0 = time.time()
    listed_items = sorted({i for c in COMBOS.values() for items, _ in c for i in items if i in IDX})
    top_by_char = common_cards()
    wanted = sorted({n for t in top_by_char for n in t} | set(listed_items))
    col = {n: i for i, n in enumerate(wanted)}
    listed_by_char = {k: [tuple(col[i] for i in items) for items, _ in COMBOS[c] if all(i in IDX for i in items)] for k, c in enumerate(CHARS)}
    print(f'{len(wanted)} items, reading rows', flush = True)
    tr = read_split('train', load_logits('train'), wanted)
    te = read_split('test', load_logits('test'), wanted)
    print(f'train rows {len(tr["y"])}, test rows {len(te["y"])}  ({time.time() - t0:.0f}s)', flush = True)

    lines = []
    for kind in ['listed', 'pairs', 'triples']:
        res_list = []
        for k, c in enumerate(CHARS):
            r = run_character(k, tr, te, wanted, kind, listed_by_char, top_by_char)
            if r is None:
                continue
            res_list.append(r)
            top = np.argsort(-np.abs(r['w']))[:5]
            print(f'{kind} {c}: {len(r["terms"])} terms, lambda {r["lam"]}, validation gain {r["val_gain"]:.6f}, strongest ' +
                  ', '.join(f'{"+".join(wanted[i] for i in r["terms"][j])} {r["w"][j]:+.2f}' for j in top) + f'  ({time.time() - t0:.0f}s)', flush = True)
            with open(f'{OUT}/{kind}_{c}_terms.json', 'w') as f:
                json.dump([['+'.join(wanted[i] for i in t), float(w)] for t, w in zip(r['terms'], r['w'])], f)
        for key, label in [('w', 'fit on train'), ('wn', 'null (shuffled columns)'), ('ws', 'fit on test 60%, scored on last 40%')]:
            g, gm, gse, base, n = gains(res_list, key)
            lines.append({'terms': kind, 'variant': label, 'test_rows': n, 'offset_log_loss': round(base, 6), 'gain': round(g, 6), 'block_mean_gain': round(gm, 6),
                          'block_se': round(gse, 6), 'gain_over_se': round(gm / gse, 2) if gse > 0 else float('nan')})
            print(lines[-1], flush = True)
        pd.DataFrame(lines).to_csv(f'{OUT}/summary_{MODEL}.csv', index = False)

    print(pd.DataFrame(lines).to_string(index = False))
    print(f'done {time.time() - t0:.0f}s')
