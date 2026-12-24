'''
Step 3 of the v27 work: is the implausible single card behaviour on thin decks learned from the DATA, or is it a MODEL CLASS effect? Run from the project root after v27_stress.py:

    python scripts/v27_diag.py fit        fit an additive (logistic) reference model on the real training rows of one slice (Ironclad, A20, floors 17-33, act 2 boss label)
    python scripts/v27_diag.py compare    additive vs networks: held-out loss in the slice and on its thin decks, card effects on the bug report deck and on thin rows, deck size mechanism

The additive model is a logistic regression on the card counts (a card and its upgraded copy summed), relic flags, floor, HP, gold and the boss columns of the slice, so a card has ONE
effect that does not depend on the other cards. If it reproduces the networks' "engine card removal helps" pattern, the pattern is in the data (confounding / selection); if it does not,
the networks create it through interactions or through extrapolation to decks thinner than the data. Also written: empirical Mantel-Haenszel odds ratios by floor and deck size.
Outputs go to model_objects/bench/v27_stress/.
'''
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.getcwd()
sys.path.insert(0, f'{ROOT}/scripts')
import v27_stress as vs
from v27_stress import IDX, NC, NF, EXTRA, N_COLS, CARDS, RELICS, NAMES, OUT, DATA

CHAR = 'ironclad'
FLO = (17, 33)
HEAD = 1
BASE_CARDS = [c for c in CARDS if not c.endswith('_u')]
MIN_ROWS = 1000

def slice_rows(path, chunk = 400000):
    mm = np.memmap(path, dtype = np.int8, mode = 'r').reshape(-1, N_COLS)
    keep = []
    for a in range(0, len(mm), chunk):
        X = np.asarray(mm[a:a + chunk])
        m = (X[:, IDX[CHAR]] == 1) & (X[:, NF + EXTRA.index('asc_a20')] == 1) & (X[:, IDX['floor']] >= FLO[0]) & (X[:, IDX['floor']] <= FLO[1]) & (X[:, -5 + HEAD] >= 0)
        keep.append(X[m])
    return np.concatenate(keep)

def combine_counts(X):
    '''Card counts with the upgraded copy summed into its card (float32), columns BASE_CARDS.'''
    out = X[:, [IDX[c] for c in BASE_CARDS]].astype(np.float32)
    for j, c in enumerate(BASE_CARDS):
        if c + '_u' in IDX:
            out[:, j] += X[:, IDX[c + '_u']]
    return out

def design(X, spec = None):
    '''Feature matrix and its column names. spec = list of kept feature names from the training fit (so test rows get the same columns).'''
    cards = combine_counts(X)
    relics = X[:, [IDX[r] for r in RELICS]].astype(np.float32)
    floor = X[:, IDX['floor']].astype(int)
    f1h = np.stack([(floor == f).astype(np.float32) for f in range(FLO[0], FLO[1] + 1)], 1)
    ex = lambda c: X[:, NF + EXTRA.index(c)].astype(np.float32)
    num = np.stack([ex('hp_pct') / 100, ex('max_hp') / 100, ex('gold_25') / 40], 1)
    boss = np.stack([ex(c) for c in EXTRA if c.startswith('boss_')], 1)
    names = [f'card:{c}' for c in BASE_CARDS] + [f'relic:{r}' for r in RELICS] + [f'floor:{f}' for f in range(FLO[0], FLO[1] + 1)] + ['hp_pct', 'max_hp', 'gold'] + [c for c in EXTRA if c.startswith('boss_')]
    M = np.concatenate([cards, relics, f1h, num, boss], 1)
    if spec is None:
        keep = [i for i in range(M.shape[1]) if (names[i].startswith(('card:', 'relic:')) and (M[:, i] > 0).sum() >= MIN_ROWS) or not names[i].startswith(('card:', 'relic:'))]
        keep = [i for i in keep if (M[:, i] != 0).any()]
        return M[:, keep], [names[i] for i in keep]
    return M[:, [names.index(s) for s in spec]], spec

def fit_logistic(M, y, l2 = 1.0, iters = 60):
    '''Newton / IRLS logistic regression with an L2 penalty on every weight except the intercept; returns weights (with intercept last) and their covariance.'''
    n, d = M.shape
    A = np.concatenate([M, np.ones((n, 1), np.float32)], 1).astype(np.float64)
    w = np.zeros(d + 1)
    w[-1] = np.log(y.mean() / (1 - y.mean()))
    pen = np.full(d + 1, l2); pen[-1] = 0
    for it in range(iters):
        z = A @ w
        p = 1 / (1 + np.exp(-z))
        g = A.T @ (p - y) + pen * w
        H = (A * (p * (1 - p))[:, None]).T @ A + np.diag(pen)
        step = np.linalg.solve(H + 1e-9 * np.eye(d + 1), g)
        w -= step
        if np.abs(step).max() < 1e-6:
            break
    return w, np.linalg.inv(H + 1e-9 * np.eye(d + 1)), A @ w

def fit():
    os.makedirs(OUT, exist_ok = True)
    print('reading the training slice ...', flush = True)
    X = slice_rows(f'{DATA}/finetuning/train/train.bin')
    print(f'{len(X):,} training rows in the slice ({CHAR}, A20, floors {FLO}), act 2 boss win rate {X[:, -5 + HEAD].mean():.3f}', flush = True)
    M, names = design(X)
    y = X[:, -5 + HEAD].astype(np.float64)
    w, cov, z = fit_logistic(M, y)
    p = 1 / (1 + np.exp(-z))
    print('train log loss', float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))), 'features', len(names))
    np.savez(f'{OUT}/additive_slice.npz', w = w, cov = cov, names = np.array(names))
    T = slice_rows(f'{DATA}/finetuning/test/test.bin')
    np.savez(f'{OUT}/slice_test.npz', X = T)
    print(f'{len(T):,} test rows in the slice')

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def ece(y, p, bins = 10):
    parts = np.array_split(np.argsort(p), bins)
    return float(sum(len(c) * abs(p[c].mean() - y[c].mean()) for c in parts) / len(y))

def compare():
    A = np.load(f'{OUT}/additive_slice.npz')
    w, cov, names = A['w'], A['cov'], list(A['names'])
    T = np.load(f'{OUT}/slice_test.npz')['X']
    y = T[:, -5 + HEAD].astype(int)
    M, _ = design(T, names)
    z_add = np.concatenate([M, np.ones((len(M), 1), np.float32)], 1).astype(np.float64) @ w
    E, models = vs.model_list()
    ui = [m for m in vs.engine.ENSEMBLE_MEMBERS if m in models]
    nets = {m: (E.net(m), vs.input_index(E.registry[m])) for m in set(ui) | {'fnn_v26_final'}}
    probs = {m: sigmoid(vs.logits_of(nets[m][0], T[:, :N_COLS - 5], nets[m][1])[:, HEAD]) for m in nets}
    probs['UI_ensemble'] = np.mean([probs[m] for m in ui], 0)
    probs['additive_slice'] = sigmoid(z_add)
    lines = []
    def out(s = ''):
        print(s); lines.append(s)
    deck = T[:, :NC].astype(np.int16).sum(1)
    fl = T[:, IDX['floor']]
    q = np.array([np.quantile(deck[fl == f], 0.15) for f in range(FLO[0], FLO[1] + 1)])
    thin = deck <= q[fl - FLO[0]]
    from sklearn.metrics import roc_auc_score
    out(f'== held-out rows of the slice: {len(T):,} (thin decks, lowest 15 percent per floor: {thin.sum():,}) act 2 head ==')
    out(f"{'model':18s} {'all ll':>8s} {'all auc':>8s} {'all ece':>8s} {'thin ll':>8s} {'thin auc':>9s} {'thin ece':>9s}")
    for m in ('additive_slice', 'fnn_v26_final', 'UI_ensemble'):
        p = np.clip(probs[m], 1e-7, 1 - 1e-7)
        ll = lambda s: float(-np.mean(y[s] * np.log(p[s]) + (1 - y[s]) * np.log(1 - p[s])))
        a, t = np.ones(len(y), bool), thin
        out(f"{m:18s} {ll(a):8.4f} {roc_auc_score(y, p):8.4f} {ece(y, p):8.4f} {ll(t):8.4f} {roc_auc_score(y[t], p[t]):9.4f} {ece(y[t], p[t]):9.4f}")

    # additive card effects on the bug report deck, in points of act 2 probability, beside the networks
    case = vs.case_study_row()
    Mc, _ = design(case, names)
    zc_v = np.concatenate([Mc, np.ones((len(Mc), 1), np.float32)], 1).astype(np.float64) @ w   # one per boss variant
    S = np.load(f'{OUT}/scores_v26.npz', allow_pickle = True)
    mnames = list(S['models'])
    cs = S['case_slot']
    sel = {'UI_ensemble': [mnames.index(m) for m in ui], 'fnn_v26_final': [mnames.index('fnn_v26_final')], 'mean_all': list(range(len(mnames)))}
    rows = []
    base_nn = {g: sigmoid(S['logit_case'][ids][:, :, HEAD].astype(np.float64)).mean() for g, ids in sel.items()}
    zc = None
    for j, c in enumerate(cs):
        base = NAMES[c][:-2] if NAMES[c].endswith('_u') else NAMES[c]
        r = {'card': NAMES[c]}
        fi = names.index(f'card:{base}') if f'card:{base}' in names else None
        if fi is not None:
            lo, hi = w[fi] - 1.96 * np.sqrt(cov[fi, fi]), w[fi] + 1.96 * np.sqrt(cov[fi, fi])
            r['additive_pts'] = (sigmoid(zc_v - w[fi]) - sigmoid(zc_v)).mean() * 100
            r['add_lo'] = (sigmoid(zc_v - hi) - sigmoid(zc_v)).mean() * 100   # removing lowers z by w, CI of w flips
            r['add_hi'] = (sigmoid(zc_v - lo) - sigmoid(zc_v)).mean() * 100
            r['coef'] = w[fi]
        for g, ids in sel.items():
            a = sigmoid(S['logit_case'][ids][:, :, HEAD].astype(np.float64) + S['case_delta'][ids][:, j, :, HEAD].astype(np.float64)).mean()
            r[g + '_pts'] = (a - base_nn[g]) * 100
        rows.append(r)
    df = pd.DataFrame(rows)
    out(f"\n== bug report deck: removing one copy, change of act 2 probability in points (additive base {sigmoid(zc_v).mean() * 100:.1f}%, UI ensemble {base_nn['UI_ensemble'] * 100:.1f}%) ==")
    out(df.to_string(index = False, float_format = lambda v: f'{v:7.2f}'))

    # networks vs additive on thin rows of the slice: removal effect per card, averaged over rows holding it
    out('\n== card effects on thin rows of the slice: mean removal effect on the act 2 head, additive vs networks (cards in 300+ thin rows) ==')
    thin_ix = np.flatnonzero(thin)[:4000]
    X = T[thin_ix]
    Xc = combine_counts(X)
    Z0 = {}
    base_add = z_add[thin_ix]
    cols = [c for c in BASE_CARDS if f'card:{c}' in names and (Xc[:, BASE_CARDS.index(c)] > 0).sum() >= 300]
    recs = []
    base_nn = {m: vs.logits_of(nets[m][0], X[:, :N_COLS - 5], nets[m][1])[:, HEAD] for m in ui + ['fnn_v26_final']}
    for c in cols:
        has = np.flatnonzero(Xc[:, BASE_CARDS.index(c)] > 0)
        Xm = X[has][:, :N_COLS - 5].copy()
        pc = IDX[c] if X[has][:, IDX[c]].min() > 0 else None
        # remove the plain copy where held, else the upgraded copy
        cc = np.where(X[has][:, IDX[c]] > 0, IDX[c], IDX.get(c + '_u', IDX[c]))
        Xm[np.arange(len(has)), cc] -= 1
        d_add = sigmoid(base_add[has] - w[names.index(f'card:{c}')]) - sigmoid(base_add[has])
        d_nn = {m: sigmoid(vs.logits_of(nets[m][0], Xm, nets[m][1])[:, HEAD]) - sigmoid(base_nn[m][has]) for m in base_nn}
        recs.append({'card': c, 'rows': len(has), 'additive': d_add.mean() * 100, 'fnn_v26_final': d_nn['fnn_v26_final'].mean() * 100, 'UI_ensemble': np.mean([d_nn[m] for m in ui], 0).mean() * 100})
    ce = pd.DataFrame(recs)
    ce['sign_agree'] = np.sign(ce.additive) == np.sign(ce.UI_ensemble)
    out(f"cards: {len(ce)}; sign agreement additive vs UI ensemble {ce.sign_agree.mean():.2f}; corr {ce.additive.corr(ce.UI_ensemble):.2f}; mean |effect| additive {ce.additive.abs().mean():.2f} pts, UI ensemble {ce.UI_ensemble.abs().mean():.2f} pts, fnn_v26_final {ce.fnn_v26_final.abs().mean():.2f} pts")
    focus = ['strike', 'defend', 'flamebarrier', 'juggernaut', 'evolve', 'limitbreak', 'corruption', 'secondwind', 'ascendersbane', 'bash']
    out(ce[ce.card.isin(focus)].to_string(index = False, float_format = lambda v: f'{v:7.2f}'))
    ce.to_csv(f'{OUT}/diag_card_effects_thin_slice.csv', index = False)

    # deck size mechanism: act 2 win rate by deck size (within floor) in the data, and the networks' / additive mean removal effect of a non basic card by deck size
    out('\n== deck size within floor: data vs removal effect of a non basic card (act 2 head, points) ==')
    rank = np.zeros(len(T))
    for f in range(FLO[0], FLO[1] + 1):
        m = fl == f
        rank[m] = deck[m].argsort().argsort() / max(m.sum() - 1, 1)
    nonbasic = [c for c in BASE_CARDS if c not in ('strike', 'defend', 'ascendersbane') and f'card:{c}' in names]
    rng = np.random.default_rng(0)
    sample = rng.choice(len(T), 6000, replace = False)
    X = T[sample]
    Xc = combine_counts(X)
    draw = []
    for i in range(len(X)):
        have = [c for c in nonbasic if Xc[i, BASE_CARDS.index(c)] > 0]
        draw.append(rng.choice(have) if have else None)
    ok = np.array([d is not None for d in draw])
    X, Xs, draws = X[ok], sample[ok], [d for d in draw if d is not None]
    Xm = X[:, :N_COLS - 5].copy()
    for i, c in enumerate(draws):
        Xm[i, IDX[c] if X[i, IDX[c]] > 0 else IDX[c + '_u']] -= 1
    d_nn = np.mean([sigmoid(vs.logits_of(nets[m][0], Xm, nets[m][1])[:, HEAD]) - sigmoid(vs.logits_of(nets[m][0], X[:, :N_COLS - 5], nets[m][1])[:, HEAD]) for m in ui], 0)
    d_ad = np.array([sigmoid(z_add[s] - w[names.index(f'card:{c}')]) - sigmoid(z_add[s]) for s, c in zip(Xs, draws)])
    bins = np.minimum((rank[Xs] * 5).astype(int), 4)
    tab = []
    for b in range(5):
        r = rank[(rank * 5).astype(int).clip(0, 4) == b]
        mb = (rank * 5).astype(int).clip(0, 4) == b
        tab.append({'deck size quintile (0 = thinnest)': b, 'mean deck size': deck[mb].mean(), 'data act2 win rate': y[mb].mean(), 'additive removal pts': d_ad[bins == b].mean() * 100, 'UI ensemble removal pts': d_nn[bins == b].mean() * 100})
    out(pd.DataFrame(tab).to_string(index = False, float_format = lambda v: f'{v:7.3f}'))

    # empirical, matched: Mantel-Haenszel odds ratio of act 2 win for holding the card, stratified by floor x deck size band, thin half of the slice
    out('\n== empirical (real rows, slice test + train sample): MH odds ratio for holding the card, strata floor x deck size band of 3 ==')
    Tr = slice_rows(f'{DATA}/finetuning/train/train.bin')
    allX = np.concatenate([Tr, T])
    ay = allX[:, -5 + HEAD].astype(int)
    adeck = allX[:, :NC].astype(np.int16).sum(1)
    afl = allX[:, IDX['floor']].astype(int)
    ac = combine_counts(allX)
    stratum = (afl - FLO[0]) * 40 + np.minimum(adeck // 3, 39)
    res = []
    for c in ['flamebarrier', 'juggernaut', 'evolve', 'limitbreak', 'corruption', 'secondwind', 'bash', 'inflame', 'demonform', 'feelnopain']:
        has = ac[:, BASE_CARDS.index(c)] > 0
        a = np.bincount(stratum[has & (ay == 1)], minlength = 700).astype(float); b = np.bincount(stratum[has & (ay == 0)], minlength = 700).astype(float)
        cc = np.bincount(stratum[~has & (ay == 1)], minlength = 700).astype(float); d = np.bincount(stratum[~has & (ay == 0)], minlength = 700).astype(float)
        n = np.maximum(a + b + cc + d, 1)
        num, den = (a * d / n).sum(), (b * cc / n).sum()
        lor = np.log(num / den)
        # Robins-Breslow-Greenland variance
        P, Q = (a + d) / n, (b + cc) / n
        R, S_ = a * d / n, b * cc / n
        var = (P * R).sum() / (2 * R.sum() ** 2) + ((P * S_ + Q * R).sum()) / (2 * R.sum() * S_.sum()) + (Q * S_).sum() / (2 * S_.sum() ** 2)
        res.append({'card': c, 'rows with': int(has.sum()), 'act2 win with': ay[has].mean(), 'win without': ay[~has].mean(), 'MH log OR': lor, 'lo': lor - 1.96 * np.sqrt(var), 'hi': lor + 1.96 * np.sqrt(var)})
    out(pd.DataFrame(res).to_string(index = False, float_format = lambda v: f'{v:7.3f}'))
    out('\nStrike count (all, stratified the same way, win rate by number of Strikes held):')
    sc = ac[:, BASE_CARDS.index('strike')]
    for k in range(0, 7):
        m = sc == k
        out(f'  {k} Strikes: {int(m.sum()):7,} rows, act 2 win {ay[m].mean():.3f}, mean deck size {adeck[m].mean():.1f}, mean floor {afl[m].mean():.1f}') if m.sum() else None
    open(f'{OUT}/diag_report.txt', 'w').write('\n'.join(lines))

if __name__ == '__main__':
    {'fit': fit, 'compare': compare}[sys.argv[1]]()
