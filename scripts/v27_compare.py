'''
Main comparison on the v27 all floor test set (every floor of every A20 test run). Run from the project root:

    V27_DATA=$PWD/data/training_data_v27 V27_OUT=$PWD/model_objects/bench/v27_stress_newtest python scripts/v27_compare.py score [models=a,b,..]
    ... python scripts/v27_compare.py report

score  -> logits of each model on every test row (npy per model, float16 logits) in OUT/full/
report -> per head and per act metrics (log loss, AUC, ECE, Brier, precision/recall/F1 at 0.5), the UI ensemble (mean probability of its members), v26 recalibrated
          per head and act with logit scale and shift fitted on a random half of the rows, everything reported on the OTHER half -> OUT/full_report.csv / .txt
'''
import os, sys
import numpy as np
import pandas as pd
sys.argv_ = sys.argv
import v27_stress as vs
from v27_stress import engine, metrics, HEADS, N_COLS, NF, FLOOR, act_head, open_test, sigmoid

FULL = f'{vs.OUT}/full'
V27 = 'fnn_v27_ctrl_hp_gold_boss_asc_ep10'
V26 = 'fnn_v26_final'
EXTRA = [m for m in os.environ.get('V27_EXTRA', '').split(',') if m] # more models (score them first) reported next to v27_ctrl
SPLIT_SEED = 0

def score(spec):
    os.makedirs(FULL, exist_ok = True)
    E = engine.Engine()
    names = spec.split(',') if spec else [V27] + engine.ENSEMBLE_MEMBERS
    test = open_test()
    for n in names:
        net, idx = E.net(n), vs.input_index(E.registry[n])
        out = np.zeros((len(test), 5), np.float16)
        for a in range(0, len(test), 200000):
            X = np.asarray(test[a:a + 200000])
            out[a:a + len(X)] = net.logits(X[:, :N_COLS - 5][:, idx].astype(np.float32))
            if (a // 200000) % 5 == 0: print(n, a, flush = True)
        np.save(f'{FULL}/{n}.npy', out)
    print('done')

def fit_recal(z, y):
    '''Logistic fit y ~ sigmoid(a z + b), a few Newton steps.'''
    a, b = 1.0, 0.0
    for _ in range(25):
        p = sigmoid(a * z + b)
        w = p * (1 - p) + 1e-9
        g = np.array([((p - y) * z).sum(), (p - y).sum()])
        H = np.array([[(w * z * z).sum(), (w * z).sum()], [(w * z).sum(), w.sum()]]) + 1e-9 * np.eye(2)
        a, b = np.array([a, b]) - np.linalg.solve(H, g)
    return a, b

def report():
    test = open_test()
    lab = np.asarray(test[:, -5:])
    floor = np.asarray(test[:, FLOOR]).astype(int)
    asc = np.asarray(test[:, NF + vs.EXTRA.index('ascension')])
    rng = np.random.default_rng(SPLIT_SEED)
    fit = rng.random(len(test)) < 0.5
    Z = {n: np.load(f'{FULL}/{n}.npy').astype(np.float32) for n in [V27] + EXTRA + engine.ENSEMBLE_MEMBERS}
    ens = np.mean([sigmoid(Z[n]) for n in engine.ENSEMBLE_MEMBERS], 0)
    P = {'v27_ctrl': sigmoid(Z[V27]), 'v26_final': sigmoid(Z[V26]), 'v26_UI_ensemble': ens, **{n: sigmoid(Z[n]) for n in EXTRA}}
    head = act_head(floor)
    actname = {0: 'act1', 1: 'act2', 2: 'act3', 4: 'heart_floors'}
    # recalibrated copies: fit per (act head, v26 model output of that head) on the fit half
    for src, tag in ((Z[V26], 'v26_final_recal'), (np.log(ens / (1 - ens)), 'v26_UI_ensemble_recal')):
        out = np.zeros_like(src)
        for h in range(5):
            valid = lab[:, h] >= 0
            for k in set(head.tolist()):
                m = (head == k) & valid
                a, b = fit_recal(src[m & fit, h], lab[m & fit, h].astype(float))
                out[m, h] = a * src[m, h] + b
                out[~valid & (head == k), h] = src[~valid & (head == k), h]
        P[tag] = sigmoid(out)
    ev = ~fit
    rows = []
    def add(model, scope, mask):
        mk = mask & ev
        if mk.sum() < 1000 or len(np.unique(lab_s[mk])) < 2: return
        r = metrics(lab_s[mk].astype(float), P[model][mk, hsel]); r.update(model = model, scope = scope, n = int(mk.sum()), mean_pred = float(P[model][mk, hsel].mean()), rate = float(lab_s[mk].mean()))
        rows.append(r)
    for model in P:
        # act head: the head of the boss each row faces next, labels 0/1 only
        for k, nm in actname.items():
            hsel = k
            lab_s = lab[:, k]
            add(model, f'act_head={nm}', (head == k) & (lab_s >= 0))
            for fl in ((1, 6), (7, 11), (12, 16), (17, 22), (23, 28), (29, 33), (34, 40), (41, 46), (47, 50), (51, 60)):
                add(model, f'{nm} floors {fl[0]}-{fl[1]}', (head == k) & (floor >= fl[0]) & (floor <= fl[1]) & (lab_s >= 0))
        # every head on its own valid rows
        for h in range(5):
            hsel = h; lab_s = lab[:, h]
            add(model, f'head={HEADS[h]} all valid rows', lab_s >= 0)
    # rows of the act head pooled
    for model in P:
        z = np.zeros(len(test)); y = np.zeros(len(test)); ok = np.zeros(len(test), bool)
        for k in actname:
            m = (head == k) & (lab[:, k] >= 0)
            z[m] = P[model][m, k]; y[m] = lab[m, k]; ok |= m
        mk = ok & ev
        r = metrics(y[mk].astype(float), z[mk]); r.update(model = model, scope = 'ALL act-head rows pooled', n = int(mk.sum()), mean_pred = float(z[mk].mean()), rate = float(y[mk].mean())); rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(f'{vs.OUT}/full_report.csv', index = False)
    pd.set_option('display.width', 250); pd.set_option('display.max_rows', 500)
    cols = ['model', 'n', 'rate', 'mean_pred', 'log_loss', 'auc', 'ece', 'brier', 'precision', 'recall', 'f1']
    txt = []
    for sc, g in df.groupby('scope', sort = False):
        txt.append(f'\n== {sc}\n' + g[cols].round(4).to_string(index = False))
    open(f'{vs.OUT}/full_report.txt', 'w').write('\n'.join(txt))
    print('\n'.join(txt))

if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else 'report'
    kw = dict(a.split('=') for a in sys.argv[2:])
    score(kw.get('models')) if cmd == 'score' else report()
