'''
Check of remapping the Slay the Spire v2.2 card buffs (30 Nov 2020, after the end of the data) onto the old card and upgrade states. Run from the project root:

    python scripts/remap_check.py [model=fnn_v25_alpha_beta_mt_hp_gold_flip_synthetic] [data=training_data_v24] [rows=60000] [name=v22_remap]

There is no post patch data, so this cannot say what the right win rate is. It asks whether the remap is internally sensible for the Heart head's logit on held-out
finetuning rows that hold the card:
  dose      Mean logit when the card's upgrade column is set to k upgrade steps per copy (base copies unchanged), k = 0, 0.5, 1, 1.5, 2, 2.5, 3. k = 0 and 1 are
            states the model was trained on (old base, old +); beyond 1 is extrapolation. A smooth, roughly linear curve supports the step interpolation, a curve
            that flattens or falls past 1 says it does not.
  step      Each card's patch in units of old upgrade steps (b = new base, p = new +) from the primary stat the patch changed:
            s = (new stat - old base stat) / (old + stat - old base stat), so Blade Dance (2 / 3 shivs -> 3 / 4) is b = 1, p = 2.
  interp    Remapped rows: every plain copy at b steps, every upgraded copy at p steps. Reported as the mean change in logit and in win probability against the
            rows as they are.
  x1.33     The alternative scheme: new base = old +, new + = 1.33 of an old + card (both columns scaled).
Cumulative upgrade networks add the upgraded column onto the plain one, so to put u upgrade steps on n copies the plain column is set to n - u and the upgrade
column to u (the network sees n copies and u steps).
'''

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import interaction_bench as ib

# card: (b, p, stat) from the patch notes of v2.2 (old base -> new base, old + -> new +). Cards whose notes were ambiguous or changed several stats are left out
# (Aggregate, Reprogram, Rupture, Storm of Steel); Hemokinesis is damage only, the HP loss change is ignored.
STEPS = {
    'accuracy': (0.5, 1.5, 'damage 3/5 -> 4/6'),
    'bladedance': (1, 2, 'shivs 2/3 -> 3/4'),
    'bloodletting': (1, 2, 'energy 1/2 -> 2/3'),
    'dramaticentrance': (1, 3, 'damage 6/8 -> 8/12'),
    'eviscerate': (0.5, 1.5, 'damage 6/8 -> 7/9'),
    'goodinstincts': (1 / 3, 4 / 3, 'block 5/8 -> 6/9'),
    'hemokinesis': (0.25, 1.5, 'damage 14/18 -> 15/20 (HP loss change ignored)'),
    'phantasmalkiller': (1, 2, 'cost 2/1 -> 1/0'),
    'reflex': (1, 2, 'draw 1/2 -> 2/3'),
    'sadisticnature': (2, 4, 'damage 3/4 -> 5/7'),
    'scrape': (1, 2, 'draw 3/4 -> 4/5'),
    'slice': (1 / 3, 4 / 3, 'damage 5/8 -> 6/9'),
    'sneakystrike': (0.5, 1.5, 'damage 10/14 -> 12/16'),
    'swiftstrike': (1 / 3, 4 / 3, 'damage 6/9 -> 7/10'),
}
KS = [0, 0.5, 1, 1.5, 2, 2.5, 3]
sigmoid = ib.sigmoid


def parse(argv):
    o = {'model': 'fnn_v25_alpha_beta_mt_hp_gold_flip_synthetic', 'data': 'training_data_v24', 'rows': '60000', 'name': 'v22_remap', 'seed': '0'}
    for a in argv:
        k, v = a.split('=', 1)
        o[k] = v
    return o


def put(X, plain, up, pcol, ucol):
    Y = X.astype(np.float32)
    Y[:, pcol] = plain
    Y[:, ucol] = up
    return Y


if __name__ == '__main__':
    opts = parse(sys.argv[1:])
    ib.configure(opts['data'])
    net = ib.Net(opts['model'])
    rng = np.random.default_rng(int(opts['seed']))
    d = ib.open_split('test')
    OLD_NAMES = {'sneakystrike': 'underhandedstrike'} # the master list keeps the old in-game name for cards renamed since
    col_name = lambda c: c if c in ib.IDX else OLD_NAMES[c]
    cols = {c: (ib.IDX[col_name(c)], ib.IDX[col_name(c) + '_u']) for c in STEPS}

    # Held-out rows holding each card (any state)
    found = {c: [] for c in STEPS}
    for lo in range(0, len(d), 400000):
        block = np.asarray(d[lo:lo + 400000])
        for c, (p, u) in cols.items():
            found[c].append(lo + np.nonzero(block[:, p].astype(np.int16) + block[:, u] > 0)[0])
    out_rows, dose_rows = [], []
    for c, (b, p, stat) in STEPS.items():
        idx = np.concatenate(found[c])
        n_all = len(idx)
        idx = np.sort(rng.choice(idx, min(len(idx), int(opts['rows'])), replace = False))
        X = np.asarray(d[idx])
        pc, uc = cols[c]
        plain, upg = X[:, pc].astype(np.float32), X[:, uc].astype(np.float32)
        n = plain + upg
        base = net.logit(X)
        L = lambda pl, up: net.logit(put(X, pl, up, pc, uc))
        # dose curve, k upgrade steps on every copy
        dose = np.stack([L(n * (1 - k), n * k) for k in KS])
        mono = (np.diff(dose[[0, 2, 4, 6]], axis = 0) > 0).all(0).mean() # k = 0, 1, 2, 3 strictly rising in the row
        # remaps
        u1 = plain * b + upg * p
        remap = L(n - u1, u1)
        s133 = plain + 1.33 * upg
        r133 = L(np.zeros_like(n), s133)
        row = {'card': c, 'stat': stat, 'b': round(b, 3), 'p': round(p, 3), 'rows_held_out': n_all, 'rows_used': len(idx), 'share_with_upgraded': (upg > 0).mean(),
               'as_is_logit': base.mean(),
               'interp_dlogit': (remap - base).mean(), 'interp_dprob_rel': ((sigmoid(remap) - sigmoid(base)) / np.maximum(sigmoid(base), 1e-9)).mean(),
               'x133_dlogit': (r133 - base).mean(), 'x133_dprob_rel': ((sigmoid(r133) - sigmoid(base)) / np.maximum(sigmoid(base), 1e-9)).mean(),
               'rows_rising_k0123': mono}
        for k, z in zip(KS, dose):
            row[f'dose_k{k}'] = z.mean() - dose[0].mean()
        out_rows.append(row)
        print(f"{c:18s} b={b:.2f} p={p:.2f} rows={len(idx):6d}  dose(k=0..3 step .5, vs k=0): " + ' '.join(f'{z.mean() - dose[0].mean():+.3f}' for z in dose)
              + f"  | interp {row['interp_dlogit']:+.3f} logit {row['interp_dprob_rel'] * 100:+.1f}% rel  x1.33 {row['x133_dlogit']:+.3f} logit  rising {mono:.0%}", flush = True)

    res = pd.DataFrame(out_rows)
    folder = f"{ib.ROOT}/model_objects/bench/{opts['name']}"
    os.makedirs(folder, exist_ok = True)
    res.to_csv(f'{folder}/remap_{opts["model"]}.csv', index = False)
    print(f'\nWrote {folder}/remap_{opts["model"]}.csv')
