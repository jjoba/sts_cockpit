'''
Does a model with the ascension input behave like the game? The same held-out A20 decks are scored at A0, 5, 10, 15 and 20 (only the ascension columns change). Run from the project root:

    python scripts/ascension_check.py models=fnn_v26_ft_mt_hp_gold_asc [name=ascension_check] [data=training_data_v26_asc_a20]

Writes model_objects/bench/<name>/ascension_check.csv: per model and ascension the mean Heart win probability, and the share of decks whose Heart probability falls (no rise of more
than 0.0005) from each ascension to the next one up. Models without the ascension input give the same number at every ascension, which is the reference.
'''
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import interaction_bench as ib

LEVELS = [0, 5, 10, 15, 20]

if __name__ == '__main__':
    opts = {'name': 'ascension_check', 'data': 'training_data_v26_asc_a20', 'n': '40000'}
    for a in sys.argv[1:]:
        k, v = a.split('=', 1)
        opts[k] = v
    ib.configure(opts['data'])
    test = ib.open_split('test')
    rng = np.random.default_rng(0)
    X = np.asarray(test[np.sort(rng.choice(len(test), int(opts['n']), replace = False))])
    X = X[X[:, ib.FLOOR] >= 10]
    asc_i, a20_i = [ib.N_FEATURES + ib.EXTRA_COLS.index(c) for c in ('ascension', 'asc_a20')]
    rows = []
    for name in opts['models'].split(','):
        m = ib.Net(name)
        P = []
        for lvl in LEVELS:
            Z = X.copy()
            Z[:, asc_i], Z[:, a20_i] = lvl, int(lvl == 20)
            P.append(ib.sigmoid(m.logit(Z)))
        P = np.stack(P, 1)
        for j, lvl in enumerate(LEVELS):
            rows.append({'model': name, 'ascension': lvl, 'mean_heart_prob': P[:, j].mean(),
                         'share_falling_to_next': float((P[:, j + 1] <= P[:, j] + 0.0005).mean()) if j < len(LEVELS) - 1 else np.nan})
        print(name, [round(float(P[:, j].mean()), 4) for j in range(len(LEVELS))])
    out = f"{ib.ROOT}/model_objects/bench/{opts['name']}"
    os.makedirs(out, exist_ok = True)
    pd.DataFrame(rows).to_csv(f'{out}/ascension_check.csv', index = False)
