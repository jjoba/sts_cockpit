'''
Bug deck audit (Ironclad A20, act 2): is the model effect of a card on decks like the bug report deck supported by the data? For each case study card, among Ironclad A20 decks of the
all floor test set on floors 17-25 (act 2 head, label = beat the act 2 boss) with a deck size in a slice, the data effect of holding the card is the Mantel-Haenszel log odds ratio over
strata (floor x deck size), SE widened 4x for the correlated rows of a run. The model effect is the mean over rows holding the card of logit(deck) - logit(deck minus one copy). Run:
  V27_DATA=$PWD/data/training_data_v27 V27_OUT=<out> PYTHONPATH=ui/server:scripts python3 scripts/v27_deck_audit.py [models=a,b,c]
'''
import sys, numpy as np, pandas as pd
import v27_stress as vs
from v27_stress import IDX, NC, NF, FLOOR, CHAR0, CHARS, EXTRA, N_COLS, open_test, input_index, logits_of
import engine
opts = dict(a.split('=', 1) for a in sys.argv[1:])
MODELS = (opts.get('models') or 'fnn_v27b_ctrl_hp_gold_boss_asc_ep10,fnn_v27_fm32_adam_ep10,fnn_v27b_ds_hp_gold_boss_asc_ep10,fnn_v27b_st_hp_gold_boss_asc_ep10,fnn_v26_final').split(',')
CARDS = ['flamebarrier_u', 'evolve_u', 'limitbreak_u', 'juggernaut_u', 'secondwind', 'corruption', 'bash_u', 'strike_u']
SLICES = {'size 10-20': (10, 20), 'thin size 12-16': (12, 16)}
DEFF_SE = 4.0
ASC = NF + EXTRA.index('ascension')
test = open_test()
rows = []
for a in range(0, len(test), 400000):
    X = np.asarray(test[a:a + 400000])
    fl = X[:, FLOOR].astype(int); size = X[:, :NC].astype(np.int16).sum(1)
    m = (X[:, CHAR0 + CHARS.index('ironclad')] == 1) & (X[:, ASC] >= 20) & (fl >= 17) & (fl <= 25) & (size >= 10) & (size <= 20) & (X[:, N_COLS - 5 + 1] >= 0)
    rows.append(X[m])
X = np.concatenate(rows); fl = X[:, FLOOR].astype(int); size = X[:, :NC].astype(np.int16).sum(1); y = X[:, N_COLS - 5 + 1].astype(float)
print('neighbourhood rows', len(X), 'win rate', y.mean().round(3), flush = True)
E = engine.Engine(); rng = np.random.default_rng(0)
nets = {n: (E.net(n), input_index(E.registry[n])) for n in MODELS}
out = []
for sname, (lo, hi) in SLICES.items():
    sl = (size >= lo) & (size <= hi)
    for c in CARDS:
        col = IDX[c]; holds = X[:, col] > 0
        S = {}
        for k in np.unique(fl[sl] * 32 + size[sl]):
            pass
        key = fl * 32 + size
        a_ = b_ = c_ = d_ = 0.0; terms = []
        for k in np.unique(key[sl]):
            s = sl & (key == k); t = s & holds; u = s & ~holds
            nt, nu = t.sum(), u.sum()
            if nt and nu:
                terms.append((y[t].sum(), nt - y[t].sum(), y[u].sum(), nu - y[u].sum()))
        T = np.array(terms, float).reshape(-1, 4)
        d = {'slice': sname, 'card': c, 'rows_with': int((sl & holds).sum()), 'rows_without': int((sl & ~holds).sum())}
        if len(T) and d['rows_with'] > 300 and d['rows_without'] > 300:
            a, b, cc, dd = T.T; n = T.sum(1)
            R, Sx = (a * dd / n).sum(), (b * cc / n).sum(); lor = np.log(R / Sx)
            P, Q = (a + dd) / n, (b + cc) / n
            se = np.sqrt((P * a * dd / n).sum() / (2 * R ** 2) + ((P * b * cc + Q * a * dd) / n).sum() / (2 * R * Sx) + (Q * b * cc / n).sum() / (2 * Sx ** 2)) * DEFF_SE
            d.update(data=lor, lo=lor - 1.96 * se, hi=lor + 1.96 * se)
        pick = np.flatnonzero(sl & holds)
        if len(pick) > 0:
            pick = rng.choice(pick, min(len(pick), 25000), replace = False); Xr = X[pick]; Xm = Xr.copy(); Xm[:, col] -= 1
            for n, (net, idx) in nets.items():
                zb = logits_of(net, Xr[:, :N_COLS - 5], idx)[:, 1]; za = logits_of(net, Xm[:, :N_COLS - 5], idx)[:, 1]
                d[n.replace('fnn_', '').replace('_hp_gold_boss_asc_ep10', '')] = float((zb - za).mean())
        out.append(d); print(d, flush = True)
df = pd.DataFrame(out); pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
df.to_csv(f'{vs.OUT}/deck_audit.csv', index = False); print(df.round(3).to_string(index = False))
