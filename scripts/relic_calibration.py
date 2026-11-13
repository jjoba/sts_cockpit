'''
Boss relic calibration (experiments item 17, v26 stream). Inference only, no training. Run from the project root:

    python scripts/extract_relic_decisions.py            # once, RUN_ONE_IN=1 for every test run (writes data/bench/decisions_v26_relic_*.npy)
    python scripts/relic_calibration.py models=fnn_v25_alpha_beta_mt_hp_gold_flip_synthetic,fnn_v25_ft_mt_hp_gold_flip_every4_b256_ep40,fnn_v24_alpha_beta_mt_hp_gold,fnn_v22_alpha_beta_mt_cum name=v26_relics

Options (key=value): models (required, comma separated, the first is the model the tool uses), name (output folder under model_objects/bench, default v26_relics),
data (default training_data_v24), min_picks (relics with fewer picks are flagged, default 300).

Every decision is a boss relic offer of an A20 held-out run: the deck, relics and run state before the pick, the offered relics, the one picked (-1 = skip) and the labels
of the row. Outputs (csv, one row per relic unless stated):
  skips         how often a boss relic is skipped and how those runs end (answers: is "no boss relic at floor 17+" a state the model ever sees?)
  rows_no_relic held-out rows at floor 17+ with and without a boss relic, per floor band (the same question over every later row, not just the pick floors)
  effects       per relic and model: times offered / picked, share of offers where the model's best option is this relic, effect against skipping (what the tool shows now)
                and against the other offered relics, on the Heart head and on the head of the next boss (act 2 head at floor 17, act 3 head at floor 34)
  calibration   per relic, head and model: observed against expected on the rows where the relic was picked. Expected is rescaled per character x floor group
                so survivorship does not read as relic error; z is run clustered. delta = log(observed / expected), eb_delta its empirical Bayes shrunk value
  matched       per relic: Mantel-Haenszel log odds ratio of the next-boss label of rows where this relic was picked against rows where another relic of the same offer
                was picked, strata = offered pair x floor x character x HP tercile x deck size tercile (descriptive: pairs share decisions, no player id)
  stability     per relic: the within-offer effect of every model side by side, spread, and rank / linear correlation across models
  tiers         the first model's relics as reliable / shrunk / hidden, with the reason
'''

import os
import sys
import json
from itertools import combinations

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import interaction_bench as ib

ROOT = os.getcwd()
HEADS = ['act1', 'act2', 'act3', 'act3b', 'heart']
HEART = 4

def parse(argv):
    opts = {'name': 'v26_relics', 'data': 'training_data_v24', 'min_picks': '300'}
    for a in argv:
        k, v = a.split('=', 1)
        opts[k] = v
    if 'models' not in opts:
        raise SystemExit('usage: python scripts/relic_calibration.py models=a,b,c [name=...]')
    return opts

############### MODEL ##############

@torch.no_grad()
def head_logits(m, X, batch = 100000):
    # Same forward pass as Net.logit but every head: (n, 5). ib.Net.logit takes the last column only
    out = []
    for i in range(0, len(X), batch):
        x = torch.as_tensor(np.asarray(X[i:i + batch]), dtype = torch.float32).to(ib.device)
        if m.cols is None:
            m.use_layout()
        x = x.index_select(1, m.cols)
        if m.scale is not None:
            x = x * m.scale
        if m.base_idx is not None:
            x = x.index_add(1, m.base_idx, x.index_select(1, m.up_idx))
            if m.cap is not None:
                x = torch.minimum(x, m.cap)
        for j, (W, b) in enumerate(m.layers):
            x = x @ W.T + b
            if j < len(m.layers) - 1:
                x = torch.relu(x)
        assert x.shape[1] == len(HEADS), f'{m.name} has {x.shape[1]} outputs, a multi head model is needed'
        out.append(x.float().cpu())
    return torch.cat(out).numpy().astype(np.float64)

def option_logits(m, X, opts, shift = 1):
    # (n, 6, 5): head logits of the deck as it stands (option 0, the skip) and with each offered relic added (1-5, nan where the offer is shorter).
    # Training rows are the state on arriving at a floor, so a boss relic taken at floor 17 / 34 / 51 shows in rows from floor 18 / 35 / 52 on and the pre-pick state is the
    # normal row at 17 / 34 / 51. shift = 1 puts the with-relic states on the floor after the pick, where they exist in the data; shift = 0 is what the tool did (relic added at the pick floor)
    S = np.full((len(X), 6, len(HEADS)), np.nan)
    S[:, 0] = head_logits(m, X)
    for k in range(5):
        v = opts[:, k]
        mk = v >= 0
        if mk.any():
            x = np.asarray(X[mk]).copy()
            x[np.arange(mk.sum()), v[mk]] += 1
            for new, old in SWAP_RELICS.items():
                sw = v[mk] == ib.IDX[new]
                x[sw, ib.IDX[old]] = 0 # the swap takes the starter relic away, as in the data
            x[:, ib.FLOOR] += shift
            S[mk, k + 1] = head_logits(m, x)
    return S

############### DATA ##############

def load():
    X = np.load(f'{ROOT}/data/bench/decisions_v26_relic_X.npy', mmap_mode = 'r')
    M = np.load(f'{ROOT}/data/bench/decisions_v26_relic_M.npy').astype(np.int64)
    d = {'X': X, 'picked': M[:, 0], 'opts': M[:, 1:6], 'floor': M[:, 7], 'run': M[:, 12]}
    # Labels in head order (act1, act2, act3, act3b, heart); -1 = the head has no label on this row
    d['Y'] = np.stack([M[:, 8], M[:, 9], M[:, 10], M[:, 11], M[:, 6]], 1)
    d['char'] = np.asarray(X[:, ib.N_FEATURES - 4:ib.N_FEATURES]).argmax(1)
    d['hp'] = np.asarray(X[:, ib.N_FEATURES + ib.EXTRA_COLS.index('hp_pct')]).astype(float)
    d['deck'] = np.asarray(X[:, :len(ib.CARDS)]).astype(np.int32).sum(1)
    d['slot'] = np.where(d['picked'] < 0, 0, 1 + (d['opts'] == d['picked'][:, None]).argmax(1)) # option index of the pick
    d['next_head'] = np.where(d['floor'] == 17, 1, np.where(d['floor'] == 34, 2, -1)) # head of the boss that follows the relic's act
    return d

def name(i):
    return ib.NAMES[i]

# Relics whose value is in what they do to the deck or the starter relic, which a one-relic score does not apply (the replayed training rows do): scored by the planner, not as a relic alone
DECK_RELICS = {'astrolabe', 'pandorasbox', 'emptycage', 'callingbell', 'tinyhouse'}
SWAP_RELICS = {'blackblood': 'burningblood', 'ringoftheserpent': 'ringofthesnake', 'frozencore': 'crackedcore', 'holywater': 'purewater'} # replace the starter relic; no row of the data holds both

############### SECTIONS ##############

def run_skips(d):
    rows = []
    for f in [17, 34, 51, 0]:
        mk = (d['floor'] == f) if f else np.ones(len(d['floor']), bool)
        if not mk.any():
            continue
        for label, sel in [('skipped', mk & (d['picked'] < 0)), ('picked', mk & (d['picked'] >= 0))]:
            r = {'floor': f or 'all', 'decision': label, 'n': int(sel.sum()), 'share': float(sel.sum() / mk.sum())}
            for h, hn in enumerate(HEADS):
                y = d['Y'][sel, h]
                y = y[y >= 0]
                r[f'rate_{hn}'] = float(y.mean()) if len(y) else float('nan')
                r[f'n_{hn}'] = int(len(y))
            rows.append(r)
    return pd.DataFrame(rows)

def run_rows_without_relic(d):
    # Held-out rows of the finetuning test file at floor 17+ with and without any boss relic. The set of boss relics is every relic ever offered in a boss relic decision
    boss = np.unique(d['opts'][d['opts'] >= 0])
    boss = boss[boss >= len(ib.CARDS)]
    cols = boss
    T = ib.open_split('test')
    n = len(T)
    floors, has = [], []
    for lo in range(0, n, 200000):
        c = np.asarray(T[lo:lo + 200000])
        floors.append(c[:, ib.FLOOR].astype(np.int32))
        has.append((c[:, cols] > 0).any(1))
    floors, has = np.concatenate(floors), np.concatenate(has)
    y_cols = None
    rows = []
    for lo, hi, label in [(1, 16, 'floors 1-16'), (17, 33, 'floors 17-33 (after act 1 boss)'), (34, 50, 'floors 34-50 (after act 2 boss)'), (51, 127, 'floors 51+')]:
        mk = (floors >= lo) & (floors <= hi)
        rows.append({'band': label, 'rows': int(mk.sum()), 'rows_holding_a_boss_relic': int((mk & has).sum()), 'share_holding': float((mk & has).sum() / max(mk.sum(), 1)),
                     'rows_without': int((mk & ~has).sum())})
    return pd.DataFrame(rows)

def run_effects(d, nets, S):
    # Effect of each relic as an average over its offers: against skipping and against the other offered relics, on the Heart head and the next boss head
    N = len(d['picked'])
    opts = d['opts']
    rows = []
    nh = d['next_head']
    for m in nets:
        s = S[m.name]  # (N, 6, 5)
        valid = ~np.isnan(s[:, 1:, 0])  # (N, 5)
        K = valid.sum(1)
        for h_name, h in [('heart', HEART), ('next', None)]:
            lg = s[:, :, HEART] if h is not None else np.take_along_axis(s, np.maximum(nh, 0)[:, None, None].repeat(6, 1), 2)[:, :, 0]
            ok = (nh >= 0) if h is None else np.ones(N, bool)
            opt_lg = lg[:, 1:]
            tot = np.nansum(opt_lg, 1)
            vs_skip = opt_lg - lg[:, :1]
            vs_others = opt_lg - (tot[:, None] - opt_lg) / np.maximum(K - 1, 1)[:, None]
            best = np.nanargmax(np.where(valid, opt_lg, -np.inf), 1)
            for it in np.unique(opts[opts >= 0]):
                if it < len(ib.CARDS):
                    continue
                mk = (opts == it) & ok[:, None] & valid
                n = int(mk.sum())
                if n == 0:
                    continue
                rows.append({'relic': name(it), 'model': m.name, 'head': h_name, 'offered': n, 'picked': int(((d['picked'] == it) & ok).sum()),
                             'model_top_share': float(((best[:, None] == np.arange(5)[None]) & mk).sum() / n),
                             'vs_skip': float(vs_skip[mk].mean()), 'vs_others': float(vs_others[mk].mean()), 'sd_vs_others': float(vs_others[mk].std())})
    df = pd.DataFrame(rows)
    pick_share = pd.DataFrame([{'relic': name(it), 'player_pick_share_when_offered': float(((d['picked'] == it)).sum() / max((d['opts'] == it).sum(), 1))}
                               for it in np.unique(opts[opts >= len(ib.CARDS)])])
    return df.merge(pick_share, on = 'relic', how = 'left')

def run_calibration(d, nets, S, min_picks):
    N = len(d['picked'])
    has = d['picked'] >= 0
    grp = d['char'] * 2 + (d['floor'] == 34)
    rows = []
    for m in nets:
        s = S[m.name]
        z = s[np.arange(N), d['slot']]  # (N, 5) head logits after the pick
        p_all = 1 / (1 + np.exp(-z))
        for h, hn in enumerate(HEADS):
            y = d['Y'][:, h]
            ok = has & (y >= 0)
            if h == 1 or h == 2:
                ok = ok & (d['next_head'] == h)  # act 2 head on floor 17 decisions, act 3 head on floor 34
            if ok.sum() == 0:
                continue
            p = np.clip(p_all[:, h], 1e-6, 1 - 1e-6)
            r = np.ones(8)
            for g in range(8):
                mk = ok & (grp == g)
                if mk.any() and p[mk].sum() > 0:
                    r[g] = y[mk].sum() / p[mk].sum()
            pa = np.clip(p * r[grp], 1e-6, 0.999)
            res = (y - pa)
            res_raw = y - p
            per = []
            for it in np.unique(d['picked'][ok]):
                mk = ok & (d['picked'] == it)
                n = int(mk.sum())
                O, E = y[mk].sum(), pa[mk].sum()
                # Run clustered variance of (O - E): residuals summed by run
                cs = pd.Series(res[mk]).groupby(d['run'][mk]).sum().values
                V = float((cs ** 2).sum())
                p_obs = O / n
                lo, hi = wilson(O, n)
                delta = np.log((O + 0.5) / (E + 0.5))
                se = np.sqrt(V) / max(E, 1.0)  # delta method on E, run clustered
                per.append({'relic': name(it), 'model': m.name, 'head': hn, 'picks': n, 'obs_rate': p_obs, 'obs_lo': lo, 'obs_hi': hi, 'pred_rate_raw': float(p[mk].mean()), 'pred_rate_rescaled': E / n,
                            'obs_events': int(O), 'exp_events': float(E), 'z': float((O - E) / np.sqrt(V)) if V > 0 else float('nan'), 'z_unscaled': float(res_raw[mk].sum() / np.sqrt(max((pd.Series(res_raw[mk]).groupby(d['run'][mk]).sum().values ** 2).sum(), 1e-9))),
                            'delta': float(delta), 'delta_se': float(se), 'few_picks': n < min_picks})
            pdf = pd.DataFrame(per)
            # Empirical Bayes: shrink delta towards 0 with tau^2 from the spread of deltas beyond their own noise (method of moments), weighting relics with enough events
            big = pdf[pdf.obs_events >= 10]
            tau2 = max(float(big.delta.var() - (big.delta_se ** 2).mean()), 0.0) if len(big) > 2 else 0.0
            pdf['tau'] = np.sqrt(tau2)
            pdf['eb_delta'] = pdf.delta * (tau2 / (tau2 + pdf.delta_se ** 2).clip(lower = 1e-12))
            rows.append(pdf)
    return pd.concat(rows, ignore_index = True)

def wilson(k, n, z = 1.96):
    if n == 0:
        return float('nan'), float('nan')
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return float(c - h), float(c + h)

def run_matched(d, nets, S):
    # Mantel-Haenszel log odds ratio, per relic, of the next-boss label: pick of this relic against pick of another relic of the same offer. Strata: offered pair x floor x character x HP tercile x deck tercile
    N = len(d['picked'])
    nh = d['next_head']
    y = np.where(nh >= 0, d['Y'][np.arange(N), np.maximum(nh, 0)], -1)
    ok = (d['picked'] >= 0) & (y >= 0)
    hp_bin = np.digitize(d['hp'], np.quantile(d['hp'][ok], [1 / 3, 2 / 3]))
    deck_bin = np.digitize(d['deck'], np.quantile(d['deck'][ok], [1 / 3, 2 / 3]))
    strat = ((d['floor'] == 34).astype(int) * 4 + d['char']) * 9 + hp_bin * 3 + deck_bin
    recs = []
    for i in np.flatnonzero(ok):
        a = d['picked'][i]
        for b in d['opts'][i]:
            if b >= 0 and b != a:
                recs.append((min(a, b), max(a, b), strat[i], int(a < b), y[i]))
    R = pd.DataFrame(recs, columns = ['lo', 'hi', 'strat', 'lo_picked', 'y'])
    g = R.groupby(['lo', 'hi', 'strat', 'lo_picked', 'y']).size().unstack(['lo_picked', 'y'], fill_value = 0)
    for c in [(1, 1), (1, 0), (0, 1), (0, 0)]:
        if c not in g.columns:
            g[c] = 0
    a_, b_, c_, d_ = g[(1, 1)].values, g[(1, 0)].values, g[(0, 1)].values, g[(0, 0)].values  # lo picked: win, loss; hi picked: win, loss
    idx = g.index.to_frame(index = False)
    T = a_ + b_ + c_ + d_
    rows = []
    for it in np.unique(np.concatenate([idx.lo.values, idx.hi.values])):
        if it < len(ib.CARDS):
            continue
        as_lo, as_hi = (idx.lo.values == it), (idx.hi.values == it)
        # Exposure = this relic picked. As lo: exposed win a, exposed loss b, other win c, other loss d. As hi the roles swap
        ew = np.where(as_lo, a_, np.where(as_hi, c_, 0)); el = np.where(as_lo, b_, np.where(as_hi, d_, 0))
        ow = np.where(as_lo, c_, np.where(as_hi, a_, 0)); ol = np.where(as_lo, d_, np.where(as_hi, b_, 0))
        mk = (as_lo | as_hi) & (T > 1)
        if not mk.any():
            continue
        R_ = (ew[mk] * ol[mk] / T[mk]).sum(); S_ = (el[mk] * ow[mk] / T[mk]).sum()
        # Robins-Breslow-Greenland variance of log(R / S)
        P = (ew[mk] + ol[mk]) / T[mk]; Q = (el[mk] + ow[mk]) / T[mk]
        Rk, Sk = ew[mk] * ol[mk] / T[mk], el[mk] * ow[mk] / T[mk]
        var = (P * Rk).sum() / (2 * R_ ** 2) + ((P * Sk).sum() + (Q * Rk).sum()) / (2 * R_ * S_) + (Q * Sk).sum() / (2 * S_ ** 2) if R_ > 0 and S_ > 0 else float('nan')
        rows.append({'relic': name(it), 'picked_exposed': int((ew[mk] + el[mk]).sum() / 1), 'mh_log_or': float(np.log(R_ / S_)) if R_ > 0 and S_ > 0 else float('nan'), 'mh_se_rgb': float(np.sqrt(var)) if var == var else float('nan'),
                     'informative_cells': int(((ew[mk] + el[mk]) > 0).sum())})
    return pd.DataFrame(rows)

def run_rows_calibration(d, nets, min_rows = 300):
    # Calibration of the model on held-out rows (the in-distribution check, deck effects of the relics already replayed): rows from the floor after a boss relic pick (18+) holding each boss relic,
    # observed against expected Heart rate and next-boss rate, expected rescaled per character x floor band. Clustered by run, a new run starts where the floor does not rise
    boss = np.unique(d['opts'][d['opts'] >= len(ib.CARDS)])
    T = ib.open_split('test')
    keep, floors, chars, Ys, runs, rel_cols = [], [], [], [], [], []
    run_id, prev = 0, 0
    for lo in range(0, len(T), 200000):
        c = np.asarray(T[lo:lo + 200000])
        f = c[:, ib.FLOOR].astype(int)
        newrun = np.concatenate([[f[0] <= prev], f[1:] <= f[:-1]])
        prev = f[-1]
        rid = run_id + np.cumsum(newrun)
        run_id = rid[-1]
        mk = (f >= 18) & (c[:, boss] > 0).any(1)
        keep.append(np.asarray(c[mk][:, :ib.N_FEATURES + ib.N_EXTRA])); floors.append(f[mk]); runs.append(rid[mk])
        Ys.append(c[mk][:, -5:].astype(int)); chars.append(c[mk][:, ib.N_FEATURES - 4:ib.N_FEATURES].argmax(1))
        rel_cols.append(c[mk][:, boss] > 0)
    X, f, run, Y, ch, R = np.concatenate(keep), np.concatenate(floors), np.concatenate(runs), np.concatenate(Ys), np.concatenate(chars), np.concatenate(rel_cols)
    band = np.digitize(f, [35, 52])  # 0: after the act 1 boss, 1: after the act 2 boss, 2: after the act 3 boss
    grp = ch * 3 + band
    rows = []
    for m in nets:
        Z = head_logits(m, X)
        for h, hn in [(1, 'act2'), (2, 'act3'), (HEART, 'heart')]:
            y = Y[:, h]
            ok = y >= 0
            p = np.clip(1 / (1 + np.exp(-Z[:, h])), 1e-6, 1 - 1e-6)
            r = np.ones(12)
            for g in range(12):
                mk = ok & (grp == g)
                if mk.any() and p[mk].sum() > 0:
                    r[g] = y[mk].sum() / p[mk].sum()
            pa = np.clip(p * r[grp], 1e-6, 0.999)
            res = y - pa
            for j, it in enumerate(boss):
                mk = ok & R[:, j]
                if mk.sum() < min_rows:
                    continue
                O, E = y[mk].sum(), pa[mk].sum()
                cs = pd.Series(res[mk]).groupby(run[mk]).sum().values
                V = float((cs ** 2).sum())
                rows.append({'relic': name(it), 'model': m.name, 'head': hn, 'rows': int(mk.sum()), 'runs': int(len(cs)), 'obs_events': int(O), 'exp_events': float(E), 'obs_rate': O / mk.sum(), 'pred_rate_rescaled': E / mk.sum(),
                             'delta': float(np.log((O + 0.5) / (E + 0.5))), 'z': float((O - E) / np.sqrt(V)) if V > 0 else float('nan')})
    return pd.DataFrame(rows)

def run_shift_check(d, nets, S0, S1):
    # What moving the with-relic states from the pick floor (what the tool did) to the floor after (in the data) does to each relic's effect, Heart head
    rows = []
    for m in nets:
        for it in np.unique(d['opts'][d['opts'] >= len(ib.CARDS)]):
            mk = (d['opts'] == it)
            r = {'relic': name(it), 'model': m.name, 'offered': int(mk.sum())}
            for tag, S in [('pick_floor', S0), ('next_floor', S1)]:
                s = S[m.name][:, :, HEART]
                opt = s[:, 1:]
                tot = np.nansum(opt, 1)
                K = (~np.isnan(opt)).sum(1)
                oth = opt - (tot[:, None] - opt) / np.maximum(K - 1, 1)[:, None]
                r[f'vs_skip_{tag}'] = float((opt - s[:, :1])[mk].mean()); r[f'vs_others_{tag}'] = float(oth[mk].mean())
            rows.append(r)
    return pd.DataFrame(rows)

def run_stability(eff, nets):
    h = eff[(eff['head'] == 'heart')].pivot(index = 'relic', columns = 'model', values = 'vs_others')
    h = h[[m.name for m in nets]]
    h['spread'] = h.max(1) - h.min(1)
    h['sign_flip'] = (np.sign(h[[m.name for m in nets]]).nunique(axis = 1) > 1)
    h = h.merge(eff[eff['head'] == 'heart'].groupby('relic').offered.first(), left_index = True, right_index = True)
    corr = []
    for a, b in combinations([m.name for m in nets], 2):
        corr.append({'a': a, 'b': b, 'pearson': float(np.corrcoef(h[a], h[b])[0, 1]), 'spearman': float(h[a].corr(h[b], method = 'spearman')), 'rms_diff': float(np.sqrt(((h[a] - h[b]) ** 2).mean()))})
    return h.reset_index(), pd.DataFrame(corr)

def run_tiers(nets, eff, cal, matched, stab, min_picks, rows_cal = None):
    m0 = nets[0].name
    e = eff[(eff.model == m0) & (eff['head'] == 'heart')].set_index('relic')
    en = eff[(eff.model == m0) & (eff['head'] == 'next')].set_index('relic')
    c = cal[(cal.model == m0) & (cal['head'].isin(['act2', 'act3']))]
    # One calibration z per relic: pool the act 2 (floor 17) and act 3 (floor 34) picks by summing observed and expected events
    cp = c.groupby('relic').agg(picks = ('picks', 'sum'), obs = ('obs_events', 'sum'), exp = ('exp_events', 'sum'), delta_se = ('delta_se', 'max'), eb_delta = ('eb_delta', 'mean'), zmax = ('z', lambda v: np.nanmax(np.abs(v)) if len(v) else np.nan))
    s = stab.set_index('relic')
    mt = matched.set_index('relic')
    rows = []
    rc = rows_cal[(rows_cal.model == m0) & (rows_cal['head'] == 'heart')].set_index('relic') if rows_cal is not None else None
    for relic in e.index:
        n_pick = int(cp.picks.get(relic, 0))
        z = float(cp.zmax.get(relic, np.nan))
        spread = float(s.spread.get(relic, np.nan))
        flip = bool(s.sign_flip.get(relic, False))
        mh = float(mt.mh_log_or.get(relic, np.nan)); mhse = float(mt.mh_se_rgb.get(relic, np.nan))
        eff_n = float(en.vs_others.get(relic, np.nan))
        reasons = []
        obs, exp = float(cp.obs.get(relic, 0)), float(cp.exp.get(relic, 0))
        delta = float(np.log((obs + 0.5) / (exp + 0.5))) if exp > 0 else float('nan') # pooled log(observed / expected) of the next-boss events of the picks, expected rescaled per character x floor
        severe = False
        if n_pick < min_picks:
            reasons.append(f'only {n_pick} picks')
            severe = n_pick < 100
        if delta == delta and abs(delta) > 0.25:
            reasons.append(f'observed / expected off by {np.expm1(delta) * 100:+.0f}% on its picks'); severe = True
        elif delta == delta and abs(delta) > 0.10:
            reasons.append(f'observed / expected off by {np.expm1(delta) * 100:+.0f}% on its picks')
        if spread == spread and spread > 0.3:
            reasons.append(f'models differ by {spread:.2f} logit')
        if flip:
            reasons.append('sign flips across models')
        if mh == mh and mhse == mhse and eff_n == eff_n and np.sign(mh) != np.sign(eff_n) and abs(mh) > 2 * mhse and max(abs(mh), abs(eff_n)) > 0.15:
            reasons.append(f'matched check disagrees in sign (MH {mh:+.2f}±{mhse:.2f}, model {eff_n:+.2f}); selection is not controlled')
        if relic in DECK_RELICS:
            reasons.insert(0, 'value is in the deck changes: use the planner, a one-relic score omits them')
            severe = True
        tier = 'hidden' if severe else ('shrunk' if reasons else 'reliable')
        rows.append({'relic': relic, 'tier': tier, 'reasons': '; '.join(reasons), 'picks': n_pick, 'offered': int(e.offered[relic]), 'effect_vs_others_heart': float(e.vs_others[relic]), 'effect_vs_skip_heart': float(e.vs_skip[relic]),
                     'effect_vs_others_next': eff_n, 'mh_log_or_next': mh, 'mh_se': mhse, 'cal_delta': delta, 'cal_zmax': z, 'model_spread': spread})
    return pd.DataFrame(rows).sort_values(['tier', 'offered'], ascending = [True, False])

############### RUN ##############

if __name__ == '__main__':
    opts = parse(sys.argv[1:])
    names = opts['models'].split(',')
    min_picks = int(opts['min_picks'])
    out = f"{ROOT}/model_objects/bench/{opts['name']}"
    os.makedirs(out, exist_ok = True)
    ib.configure(opts['data'])
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40); pd.set_option('display.float_format', lambda v: f'{v:.4f}'); pd.set_option('display.max_rows', 200)
    nets = [ib.Net(n) for n in names]
    d = load()
    print(f"{len(d['picked'])} boss relic decisions, {len(np.unique(d['run']))} runs")
    Xs = np.asarray(d['X'])
    S0 = {m.name: option_logits(m, Xs, d['opts'], shift = 0) for m in nets}
    S = {m.name: option_logits(m, Xs, d['opts'], shift = 1) for m in nets}
    shift = run_shift_check(d, nets, S0, S); shift.to_csv(f'{out}/shift_check.csv', index = False)
    s1 = shift[shift.model == nets[0].name]
    print('\n=== moving the with-relic state to the next floor, first model, Heart head ===\nmean |change| in effect against the others', float((s1.vs_others_next_floor - s1.vs_others_pick_floor).abs().mean()),
          '\nmean |change| in effect against skip', float((s1.vs_skip_next_floor - s1.vs_skip_pick_floor).abs().mean()), '\ncorrelation of effects against skip', float(np.corrcoef(s1.vs_skip_next_floor, s1.vs_skip_pick_floor)[0, 1]))
    rc = run_rows_calibration(d, nets); rc.to_csv(f'{out}/rows_calibration.csv', index = False)

    skips = run_skips(d); skips.to_csv(f'{out}/skips.csv', index = False); print('\n=== skips ===\n', skips.to_string(index = False))
    rows = run_rows_without_relic(d); rows.to_csv(f'{out}/rows_no_relic.csv', index = False); print('\n=== rows without a boss relic ===\n', rows.to_string(index = False))
    eff = run_effects(d, nets, S); eff.to_csv(f'{out}/effects.csv', index = False)
    cal = run_calibration(d, nets, S, min_picks); cal.to_csv(f'{out}/calibration.csv', index = False)
    matched = run_matched(d, nets, S); matched.to_csv(f'{out}/matched.csv', index = False)
    stab, corr = run_stability(eff, nets); stab.to_csv(f'{out}/stability.csv', index = False); corr.to_csv(f'{out}/stability_corr.csv', index = False)
    print('\n=== stability (Heart head, effect against the other offered relics) ===\n', corr.to_string(index = False))
    tiers = run_tiers(nets, eff, cal, matched, stab, min_picks, rc); tiers.to_csv(f'{out}/tiers.csv', index = False)
    print('\n=== tiers (first model) ===\n', tiers.to_string(index = False))
    print(f'\nWritten to {out}')
