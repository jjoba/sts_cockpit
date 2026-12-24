'''
Audit of the stress rules (v27_stress_rules.py) against the real data: for each rule, the empirical effect of holding the target card, among decks that satisfy the rule's
precondition, as a Mantel-Haenszel odds ratio over strata (character x 5 floors x deck size), on the act head label of the all floor test set. Compared with what the models
imply (minus their median one copy removal delta, report_<tag>_rules.csv). Run:  V27_DATA=$PWD/data/training_data_v27 V27_OUT=... python scripts/v27_rule_audit.py [tag=fmr]
A rule is "contradicted by the data" when the confidence interval of the data effect lies beyond the tolerance on the side the rule forbids. Rows of one run are correlated
(about 19 floors a run), so the interval is widened by DEFF_SE.
'''
import sys
import numpy as np, pandas as pd
import v27_stress as vs
from v27_stress import RULES, TOL, held, known, act_head, group_of, open_test, FLOOR, NC, CHAR0, CHARS, BLOCK_SKILLS, NAMES, IDX
DEFF_SE = 4.0
from v27_stress_rules import CURSES
RULES = RULES + [dict(id = 'curse_other_than_bane', chars = None, target = [c for c in CURSES if c != 'ascendersbane'], absent = ['bluecandle', 'omamori'], expect = 'not_useful')] # every A20 deck holds Ascender's Bane, so the data has no decks without it
tag = (sys.argv[1] if len(sys.argv) > 1 else 'fmr').split('=')[-1]
test = open_test()
def precond(rule, X):
    ok = np.ones(len(X), bool)
    if rule.get('chars'): ok &= np.isin(X[:, CHAR0:CHAR0 + 4].argmax(1), [CHARS.index(c) for c in rule['chars']])
    if rule.get('present_any'): ok &= held(X, known(rule['present_any'])) > 0
    if rule.get('absent'): ok &= held(X, known(rule['absent'])) == 0
    if rule.get('needs_block'): ok &= held(X, [b for b in BLOCK_SKILLS if b not in rule['target']]) >= 2
    return ok
acc = {r['id']: {} for r in RULES}                    # stratum -> [n_T, w_T, n_C, w_C]
for a in range(0, len(test), 400000):
    X = np.asarray(test[a:a + 400000]); fl = X[:, FLOOR].astype(int); h = act_head(fl)
    y = X[np.arange(len(X)), X.shape[1] - 5 + h]; valid = y >= 0
    g = group_of(X); size = np.minimum(X[:, :NC].astype(np.int16).sum(1) // 4, 12)
    for r in RULES:
        tg = held(X, known(r['target'])) > 0
        m = precond(r, X) & valid
        if not m.any(): continue
        key = g * 16 + size
        for t in (True, False):
            sel = m & (tg == t)
            ks, inv = np.unique(key[sel], return_inverse = True)
            n = np.bincount(inv); w = np.bincount(inv, weights = y[sel])
            for k, nn, ww in zip(ks, n, w):
                v = acc[r['id']].setdefault(int(k), [0, 0, 0, 0]); v[0 if t else 2] += nn; v[1 if t else 3] += ww
rules = pd.read_csv(f'{vs.OUT}/report_{tag}_rules.csv')
groups = {'ctrl': 'fnn_v27_ctrl_hp_gold_boss_asc_ep10', 'v27b': 'fnn_v27b_ctrl_hp_gold_boss_asc_ep10', 'fm': 'fnn_v27_fm32_adam_ep10', 'v26recal': 'fnn_v26_final_recal', 'ens': 'UI_ensemble'}
rows = []
for r in RULES:
    S = np.array(list(acc[r['id']].values()), float).reshape(-1, 4)
    S = S[(S[:, 0] > 0) & (S[:, 2] > 0)]
    nT, nC = S[:, 0].sum(), S[:, 2].sum()
    d = {'rule': r['id'], 'expect': r['expect'], 'rows_with': int(nT), 'rows_without': int(nC)}
    if len(S) and nT > 200:
        a, b, c, dd = S[:, 1], S[:, 0] - S[:, 1], S[:, 3], S[:, 2] - S[:, 3]
        n = S.sum(1) if False else S[:, 0] + S[:, 2]
        R, Sx = (a * dd / n).sum(), (b * c / n).sum()
        lor = np.log(R / Sx)
        P, Q = (a + dd) / n, (b + c) / n
        se = np.sqrt((P * a * dd / n).sum() / (2 * R ** 2) + ((P * b * c + Q * a * dd) / n).sum() / (2 * R * Sx) + (Q * b * c / n).sum() / (2 * Sx ** 2)) * DEFF_SE
        d.update(data_effect = lor, lo = lor - 1.96 * se, hi = lor + 1.96 * se)
        # the rule forbids: not_useful -> card useful (effect > +TOL); not_harmful -> card harmful (effect < -TOL)
        d['verdict'] = ('CONTRADICTED by data' if d['lo'] > TOL else 'data unclear' if d['hi'] > TOL else 'supported') if r['expect'] == 'not_useful' else ('CONTRADICTED by data' if d['hi'] < -TOL else 'data unclear' if d['lo'] < -TOL else 'supported')
    for k, g in groups.items():
        x = rules[(rules.rule == r['id']) & (rules.group == g)]
        if len(x): d[f'{k}_effect'] = -float(x.median_delta_logit.iloc[0]); d[f'{k}_viol'] = float(x.violation_rate.iloc[0])
    rows.append(d)
df = pd.DataFrame(rows); pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
df.to_csv(f'{vs.OUT}/rule_audit.csv', index = False)
print(df.round(3).to_string(index = False))
