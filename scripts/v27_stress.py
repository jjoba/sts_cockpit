'''
Thin / rare deck stress set for the v27 work (the average test metrics do not show implausible card effects on unusual decks). Run from the project root:

    python scripts/v27_stress.py select                 pick the strata and rule rows from the v26 test file          -> model_objects/bench/v27_stress/strata.npz
    python scripts/v27_stress.py score [models=a,b,..]  score every model: logits on the strata + one-copy removal effects -> scores_<tag>.npz   (default: all finished v26 models)
    python scripts/v27_stress.py report [tag=v26]       metrics, effect spread, rule violations, the ensemble as a baseline -> report_<tag>.csv / .txt

Strata (rows of the test file, all floors and ascensions): control (random), thin (deck size in the lowest 10 percent of its character x 5 floor group), atypical (lowest 5 percent
likelihood of the card set under independent per group card frequencies, i.e. rare combinations), plus rows of each game logic rule (v27_stress_rules.py).
Effects: for every card column held, one copy removed, change of every head's logit. Heads are [act1, act2, act3, act3b, heart]; a row's "act head" is the head of the boss it faces next.
'''
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.getcwd()
sys.path.insert(0, f'{ROOT}/ui/server')
sys.path.insert(0, f'{ROOT}/scripts')
import engine
from build_metrics import metrics
from v27_stress_rules import RULES, TOL, BLOCK_SKILLS
sys.path.insert(0, f'{ROOT}/scripts')

DATA = os.environ.get('V27_DATA', f'{ROOT}/data/training_data_v26_asc') # set V27_DATA=<root>/data/training_data_v27 for the all floor test set
OUT = os.environ.get('V27_OUT', f'{ROOT}/model_objects/bench/v27_stress')
LAYOUT = json.load(open(f'{DATA}/layout.json'))
CARDS = [l.strip() for l in open(f'{ROOT}/data/master_lists/master_card_list.txt')]
RELICS = [l.strip() for l in open(f'{ROOT}/data/master_lists/master_relic_list.txt')]
NAMES = CARDS + RELICS + ['floor', 'defect', 'ironclad', 'the_silent', 'watcher']
IDX = {n: i for i, n in enumerate(NAMES)}
NC, NF = len(CARDS), LAYOUT['n_base']
EXTRA = LAYOUT['extra_cols']
N_COLS = NF + len(EXTRA) + LAYOUT['n_labels']
FLOOR, CHAR0 = IDX['floor'], IDX['defect']
CHARS = ['defect', 'ironclad', 'the_silent', 'watcher']
HEADS = ['act1', 'act2', 'act3', 'act3b', 'heart']
CHUNK = 100000
N_SET, N_EFFECT, N_RULE = 30000, 2500, 1000

def open_test():
    return np.memmap(f'{DATA}/finetuning/test/test.bin', dtype = np.int8, mode = 'r').reshape(-1, N_COLS)

def act_head(floor):
    '''Head of the boss a row at this floor faces next: act 1 boss to floor 16, act 2 to 33, act 3 to 50, then the Heart.'''
    return np.where(floor <= 16, 0, np.where(floor <= 33, 1, np.where(floor <= 50, 2, 4)))

def held(X, names):
    '''Copies held (plain + upgraded) of each name, summed, per row; names missing from the columns are ignored.'''
    cols = [IDX[c] for n in names for c in (n, n + '_u') if c in IDX]
    return X[:, cols].astype(np.int16).sum(1) if cols else np.zeros(len(X), np.int16)

def known(names):
    bad = [n for n in names if n not in IDX]
    if bad:
        print('  (rule names not in the columns, ignored:', bad, ')')
    return [n for n in names if n in IDX]

def rule_mask(rule, X):
    ok = np.ones(len(X), bool)
    if rule.get('chars'):
        ok &= np.isin(X[:, CHAR0:CHAR0 + 4].argmax(1), [CHARS.index(c) for c in rule['chars']])
    if held(X, known(rule['target'])).sum() == 0:
        return np.zeros(len(X), bool)
    ok &= held(X, known(rule['target'])) > 0
    if rule.get('present_any'):
        ok &= held(X, known(rule['present_any'])) > 0
    if rule.get('absent'):
        ok &= held(X, known(rule['absent'])) == 0
    if rule.get('needs_block'):
        ok &= held(X, [b for b in BLOCK_SKILLS if b not in rule['target']]) >= 2
    return ok

def group_of(X):
    return X[:, CHAR0:CHAR0 + 4].argmax(1) * 20 + np.minimum(X[:, FLOOR].astype(int) // 5, 19)

def select():
    os.makedirs(OUT, exist_ok = True)
    test = open_test()
    n = len(test)
    rng = np.random.default_rng(0)
    # pass 1: card inclusion frequency per group
    count, size = np.zeros((80, NC)), np.zeros(80)
    for a in range(0, n, CHUNK):
        X = np.asarray(test[a:a + CHUNK, :NF])
        g = group_of(X)
        for k in np.unique(g):
            m = g == k
            count[k] += (X[m, :NC] > 0).sum(0)
            size[k] += m.sum()
    p = np.clip((count + 0.5) / (size[:, None] + 1), 1e-4, 1 - 1e-4)
    w, base = np.log(p / (1 - p)), np.log(1 - p).sum(1)
    # pass 2: deck size, likelihood, rule masks
    deck, ll, group, floor = (np.zeros(n, np.int16), np.zeros(n, np.float32), np.zeros(n, np.int16), np.zeros(n, np.int16))
    masks = {r['id']: np.zeros(n, bool) for r in RULES}
    for a in range(0, n, CHUNK):
        X = np.asarray(test[a:a + CHUNK, :NF])
        sl = slice(a, a + len(X))
        g = group_of(X)
        group[sl], floor[sl] = g, X[:, FLOOR]
        deck[sl] = X[:, :NC].astype(np.int16).sum(1)
        pres = (X[:, :NC] > 0).astype(np.float32)
        ll[sl] = (pres * w[g]).sum(1) + base[g]
        for r in RULES:
            masks[r['id']][sl] = rule_mask(r, X)
    strata = {}
    ok = floor >= 5
    q_deck, q_ll = np.full(80, -1.0), np.full(80, -1e9)
    for k in range(80):
        m = (group == k) & ok
        if m.sum() > 200:
            q_deck[k], q_ll[k] = np.quantile(deck[m], 0.10), np.quantile(ll[m], 0.05)
    strata['control'] = np.flatnonzero(floor >= 1)
    strata['thin'] = np.flatnonzero(ok & (deck <= q_deck[group]))
    strata['atypical'] = np.flatnonzero(ok & (ll <= q_ll[group]))
    out = {}
    for name, idx in strata.items():
        out[name] = np.sort(rng.choice(idx, min(N_SET, len(idx)), replace = False))
        print(f'{name}: {len(idx):,} rows in the stratum, {len(out[name]):,} sampled; mean deck size {deck[out[name]].mean():.1f}, mean floor {floor[out[name]].mean():.1f}')
    for r in RULES:
        idx = np.flatnonzero(masks[r['id']])
        out['rule_' + r['id']] = np.sort(rng.choice(idx, min(N_RULE, len(idx)), replace = False)) if len(idx) else np.zeros(0, int)
        print(f"rule {r['id']}: {len(idx):,} rows")
    np.savez(f'{OUT}/strata.npz', **out, deck = deck, ll = ll, floor = floor)

def case_study_row():
    '''The deck from the bug report: Ironclad A20 floor 20, 15 cards, no Strength or Status sources. Run state at the neutral values (70 percent HP, 75 max HP, 125 gold, no known boss).'''
    x = np.zeros(N_COLS, np.int8)
    from run_state import boss_state
    for c, k in {'strike': 4, 'defend': 2, 'strike_u': 1, 'bash_u': 1, 'evolve_u': 1, 'secondwind': 1, 'corruption': 1, 'limitbreak_u': 1, 'juggernaut_u': 1, 'flamebarrier_u': 1, 'ascendersbane': 1,
                 'burningblood': 1, 'floor': 20, 'ironclad': 1}.items():
        x[IDX[c]] = k
    neutral = dict(hp_pct = 70, max_hp = 75, gold_25 = 5, ascension = 20, asc_a20 = 1)
    for c, v in neutral.items():
        x[NF + EXTRA.index(c)] = v
    # floor 20: the act 1 and act 2 bosses are visible but not given, so average over the engine's boss variants (the real rows never have all boss columns at zero at floor 17+)
    rows = []
    for v in engine.boss_variants({'floor': 20, 'boss': {}}):
        r = x.copy()
        for c, val in boss_state(v, 20).items():
            r[NF + EXTRA.index(c)] = val
        rows.append(r)
    return np.stack(rows)

def model_list(spec = None):
    E = engine.Engine()
    if spec:
        names = spec.split(',')
    else:
        names = sorted(n for n, i in E.registry.items() if i.get('supported') and i.get('version') == 26 and i.get('outputs') == 5 and n != engine.ENSEMBLE_ID)
    return E, names

def input_index(info):
    return list(range(NF)) + [NF + EXTRA.index(c) for c in info['extras']]

def logits_of(net, X, idx):
    return np.concatenate([net.logits(X[a:a + 50000][:, idx].astype(np.float32)) for a in range(0, len(X), 50000)])

def score(spec = None, tag = 'v26'):
    '''Logits of each model on the strata rows, and removal effects on the first N_EFFECT rows of each stratum and every rule row.'''
    st = np.load(f'{OUT}/strata.npz')
    test = open_test()
    E, names = model_list(spec)
    sets = {k: st[k] for k in st.files if k not in ('deck', 'll', 'floor') and len(st[k])}
    rows = {k: np.asarray(test[v]) for k, v in sets.items()}
    case = case_study_row()
    print(f'{len(names)} models, sets: { {k: len(v) for k, v in rows.items()} }', flush = True)
    nets = {n: (E.net(n), input_index(E.registry[n])) for n in names}
    out = {'models': np.array(names), 'heads_trained': np.array([[h in E.registry[n]['heads'] for h in HEADS] for n in names])}
    for k, X in rows.items():
        out[f'rows_{k}'] = sets[k]
        out[f'logit_{k}'] = np.stack([logits_of(nets[n][0], X[:, :N_COLS - 5], nets[n][1]) for n in names]).astype(np.float32)
        out[f'label_{k}'] = X[:, -5:]
    out['logit_case'] = np.stack([logits_of(nets[n][0], case[:, :N_COLS - 5], nets[n][1]) for n in names]).astype(np.float32)
    # one-copy removal effects
    for k, X in rows.items():
        sub = X if k.startswith('rule_') else X[:N_EFFECT]
        present = [np.flatnonzero(r[:NC] > 0) for r in sub]
        K = max(len(p) for p in present) if present else 0
        slot = np.full((len(sub), K), -1, np.int16)
        for i, p in enumerate(present):
            slot[i, :len(p)] = p
        delta = np.zeros((len(names), len(sub), K, 5), np.float16)
        for a in range(0, len(sub), 300):
            blk, sl = sub[a:a + 300], slot[a:a + 300]
            ri, si = np.nonzero(sl >= 0)
            Xm = blk[ri][:, :N_COLS - 5].copy()
            Xm[np.arange(len(ri)), sl[ri, si]] -= 1
            for m, n in enumerate(names):
                net, idx = nets[n]
                d = logits_of(net, Xm, idx) - out[f'logit_{k}'][m, a:a + 300][ri]
                delta[m, a + ri, si] = d
        out[f'slot_{k}'], out[f'delta_{k}'] = slot, delta
        print(k, 'effects', delta.shape, flush = True)
    case_slots = np.flatnonzero(case[0, :NC] > 0)
    V = len(case)
    Xm = np.tile(case[:, :N_COLS - 5], (len(case_slots), 1))                  # slot-major: slot s, variant v at row s * V + v
    Xm[np.arange(len(Xm)), np.repeat(case_slots, V)] -= 1
    out['case_slot'] = case_slots
    out['case_delta'] = np.stack([(logits_of(nets[n][0], Xm, nets[n][1]).reshape(len(case_slots), V, 5) - out['logit_case'][m][None]) for m, n in enumerate(names)]).astype(np.float32)   # models x slots x variants x heads
    np.savez(f'{OUT}/scores_{tag}.npz', **out)
    print('saved', f'{OUT}/scores_{tag}.npz')

sigmoid = lambda z: 1 / (1 + np.exp(-z))

SHOW_EXTRA = [g for g in os.environ.get('V27_GROUP', '').split(',') if g] # extra model names listed next to the UI ensemble in the report

def report(tag = 'v26'):
    S = np.load(f'{OUT}/scores_{tag}.npz', allow_pickle = True)
    st = np.load(f'{OUT}/strata.npz')
    names = list(S['models'])
    ui = [n for n in engine.ENSEMBLE_MEMBERS if n in names]
    # member groups: every model, the UI ensemble (its six members' mean probability), the mean of every model
    groups = {n: [n] for n in names}
    groups['UI_ensemble'], groups['mean_all'] = ui, names
    gi = {g: [names.index(m) for m in ms] for g, ms in groups.items()}
    floors = {k[len('rows_'):]: st['floor'][S[k]] for k in S.files if k.startswith('rows_')}
    lines, table = [], []
    def out(s = ''):
        print(s); lines.append(s)

    # 1. metrics per stratum: Heart head and the act head
    for k in ('control', 'thin', 'atypical'):
        lab, fl = S[f'label_{k}'], floors[k]
        hd = act_head(fl)
        for g, ids in gi.items():
            p_all = sigmoid(S[f'logit_{k}'][ids].astype(np.float64)).mean(0)
            for hname, h in (('heart', np.full(len(fl), 4)), ('act', hd)):
                p = p_all[np.arange(len(fl)), h]
                y = lab[np.arange(len(fl)), h]
                m = y >= 0
                if m.sum() > 500 and len(np.unique(y[m])) == 2:
                    table.append({'stratum': k, 'group': g, 'head': hname, 'rows': int(m.sum()), **metrics(y[m].astype(int), p[m])})
    df = pd.DataFrame(table)
    pd.set_option('display.width', 250); pd.set_option('display.max_rows', 400); pd.set_option('display.float_format', lambda v: f'{v:.4f}')
    show = df[df.group.isin(['UI_ensemble', 'mean_all', 'fnn_v26_final_pre2', 'fnn_v26_final'] + SHOW_EXTRA)]
    out('== metrics per stratum (Heart head, and the act head of the next boss), threshold 0.5 ==')
    out(show.to_string(index = False))
    out('\nall 33 models, spread of the Heart log loss / ECE per stratum (min, median, max):')
    for k in ('control', 'thin', 'atypical'):
        d = df[(df.stratum == k) & (df['head'] == 'heart') & ~df.group.isin(['UI_ensemble', 'mean_all'])]
        out(f"  {k:9s} log_loss {d.log_loss.min():.4f} {d.log_loss.median():.4f} {d.log_loss.max():.4f}   ece {d.ece.min():.4f} {d.ece.median():.4f} {d.ece.max():.4f}   auc {d.auc.min():.4f} {d.auc.median():.4f} {d.auc.max():.4f}")
    df.to_csv(f'{OUT}/report_{tag}_metrics.csv', index = False)

    # 2. effect spread across models and the size of the extreme effects, on the act head, in probability points
    def removal(k, ids):
        '''(rows x slots) change of the act head's probability from removing one copy, for the mean probability of the models in ids.'''
        L, D = S[f'logit_{k}'][ids].astype(np.float64), S[f'delta_{k}'][ids].astype(np.float64)
        n = D.shape[2]
        h = act_head(floors[k][:D.shape[1]])
        rr = np.arange(D.shape[1])
        before = sigmoid(L[:, rr, h])                                 # models x rows
        after = sigmoid(L[:, rr, h][:, :, None] + D[np.arange(len(ids))[:, None, None], rr[None, :, None], np.arange(n)[None, None, :], h[None, :, None]])
        return after.mean(0) - before.mean(0)[:, None], after - before[:, :, None]
    out('\n== removal effects on the act head (points of probability), valid slots only ==')
    out(f"{'stratum':10s} {'group':22s} {'median|d|':>9s} {'p90|d|':>7s} {'share>10pts':>11s} {'share>5pts':>10s}   (UI_ensemble and mean_all are the mean prob of their members)")
    eff_rows = []
    for k in ('control', 'thin', 'atypical'):
        slot = S[f'slot_{k}']
        valid = slot >= 0
        for g in ('UI_ensemble', 'mean_all', 'fnn_v26_final', 'fnn_v26_final_pre2') + tuple(SHOW_EXTRA):
            d, _ = removal(k, gi[g])
            v = np.abs(d[valid]) * 100
            eff_rows.append({'stratum': k, 'group': g, 'median_abs': np.median(v), 'p90_abs': np.quantile(v, 0.9), 'share_gt10': (v > 10).mean(), 'share_gt5': (v > 5).mean()})
            out(f"{k:10s} {g:22s} {np.median(v):9.2f} {np.quantile(v, .9):7.2f} {(v > 10).mean():11.4f} {(v > 5).mean():10.4f}")
        # spread across the 33 models of the effect of the same (row, card)
        _, per = removal(k, gi['mean_all'])
        sd = per.std(0)[valid] * 100
        eff_rows.append({'stratum': k, 'group': 'sd_across_models', 'median_abs': np.median(sd), 'p90_abs': np.quantile(sd, 0.9), 'share_gt10': np.nan, 'share_gt5': np.nan})
        out(f"{k:10s} {'sd across 33 models':22s} {np.median(sd):9.2f} {np.quantile(sd, .9):7.2f}")
    pd.DataFrame(eff_rows).to_csv(f'{OUT}/report_{tag}_effects.csv', index = False)

    # 3. game logic rules: violation rate per group
    out('\n== rule violations (share of (row, target copy) pairs breaking the rule, tolerance %.2f logits on the act head; models x rules) ==' % TOL)
    rule_rows = []
    for r in RULES:
        k = 'rule_' + r['id']
        if f'delta_{k}' not in S.files:
            continue
        slot = S[f'slot_{k}']
        target_cols = [IDX[c] for n in known(r['target']) for c in (n, n + '_u') if c in IDX]
        sel = np.isin(slot, target_cols)
        if sel.sum() == 0:
            continue
        hd = act_head(floors[k])
        for g in list(gi):
            L, D = S[f'logit_{k}'][gi[g]].astype(np.float64), S[f'delta_{k}'][gi[g]].astype(np.float64)
            rr = np.arange(L.shape[1])
            before = sigmoid(L[:, rr, hd]).mean(0)
            # delta of the mean probability in logit units: use the logit of the averaged probability before and after
            after = sigmoid(L[:, rr, hd][:, :, None] + D[np.arange(len(gi[g]))[:, None, None], rr[None, :, None], np.arange(D.shape[2])[None, None, :], hd[None, :, None]]).mean(0)
            lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
            dl = (lg(after) - lg(before)[:, None])[sel]
            viol = (dl > TOL) if r['expect'] == 'not_harmful' else (dl < -TOL)
            rule_rows.append({'rule': r['id'], 'group': g, 'pairs': int(sel.sum()), 'violation_rate': float(viol.mean()), 'median_delta_logit': float(np.median(dl)),
                              'share_beyond_2tol': float(((dl > 2 * TOL) if r['expect'] == 'not_harmful' else (dl < -2 * TOL)).mean())})
    rdf = pd.DataFrame(rule_rows)
    if len(rdf):
        piv = rdf.pivot(index = 'rule', columns = 'group', values = 'violation_rate')
        model_cols = [c for c in piv.columns if c in names]
        summ = pd.DataFrame({'UI_ensemble': piv['UI_ensemble'], 'mean_all': piv['mean_all'], 'fnn_v26_final': piv.get('fnn_v26_final'), **{g: piv[g] for g in SHOW_EXTRA}, 'members_min': piv[model_cols].min(1), 'members_median': piv[model_cols].median(1), 'members_max': piv[model_cols].max(1)})
        out(summ.to_string())
        out('pairs per rule: ' + ', '.join(f"{r}={int(g.pairs.iloc[0])}" for r, g in rdf.groupby('rule')))
        rdf.to_csv(f'{OUT}/report_{tag}_rules.csv', index = False)
        # data anchored view: a model's median effect of HOLDING the target (minus its median removal delta) against the effect measured in real decks (v27_rule_audit.py -> rule_audit.csv),
        # and the share of pairs beyond twice the tolerance. A model should sit near the data effect, however noisy single pairs are
        audit_path = f'{OUT}/rule_audit.csv'
        if os.path.exists(audit_path):
            au = pd.read_csv(audit_path).set_index('rule')
            sel_groups = ['UI_ensemble', 'fnn_v26_final'] + SHOW_EXTRA
            out('\n== rules against the data: median effect of holding the card (logits), model minus data (bias), and share of pairs beyond %.2f logits ==' % (2 * TOL))
            t = pd.DataFrame({'data_effect': au['data_effect']})
            for g in sel_groups:
                x = rdf[rdf.group == g].set_index('rule')
                t[g[-24:] + ' bias'] = -x['median_delta_logit'] - au['data_effect']
                t[g[-24:] + ' >2tol'] = x['share_beyond_2tol']
            out(t.dropna(subset = ['data_effect']).to_string(float_format = lambda v: f'{v:7.3f}'))
            out('(data effect needs the audit run first; Ascenders Bane excluded from curse_removal, juggernaut_corruption_block is data-unclear)')

    # 4. the bug report deck
    out('\n== case study: Ironclad A20 floor 20 thin deck (act 2 head, points of probability from removing one copy) ==')
    cs = S['case_slot']
    Lc, Dc = S['logit_case'].astype(np.float64), S['case_delta'].astype(np.float64)       # M x V x 5, M x S x V x 5
    p_before = sigmoid(Lc[:, :, 1]).mean(1)                                               # per model: mean over boss variants
    p_after = sigmoid(Lc[:, None, :, 1] + Dc[:, :, :, 1]).mean(2)                         # M x S
    rows = []
    for g in ('UI_ensemble', 'fnn_v26_final', 'mean_all') + tuple(SHOW_EXTRA):
        ids = gi[g]
        b = p_before[ids].mean()
        rows.append(pd.Series(np.concatenate([[b * 100], (p_after[ids].mean(0) - b) * 100]), index = ['base %'] + [NAMES[c] for c in cs], name = g))
    c = pd.DataFrame(rows).T
    c['sd_33'] = np.concatenate([[p_before.std() * 100], (p_after - p_before[:, None]).std(0) * 100])
    out(c.to_string(float_format = lambda v: f'{v:7.2f}'))
    open(f'{OUT}/report_{tag}.txt', 'w').write('\n'.join(lines))

if __name__ == '__main__':
    cmd = sys.argv[1]
    opts = dict(a.split('=', 1) for a in sys.argv[2:])
    if cmd == 'select':
        select()
    elif cmd == 'score':
        score(opts.get('models'), opts.get('tag', 'v26'))
    elif cmd == 'report':
        report(opts.get('tag', 'v26'))
