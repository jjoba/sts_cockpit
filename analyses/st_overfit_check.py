'''Train runs vs held-out runs, same A20 rows definition: log loss and ECE of the set transformer checkpoints on a random sample of A20 rows from the training file (runs the models trained on)
and a same-size random sample of the test file (held-out runs). Rows of all floors, act head label of the row's next boss and the Heart head. Compare the gap (test - train) across epochs.
  PYTHONPATH=ui/server:scripts V27_DATA=$PWD/data/training_data_v27 python3 analyses/st_overfit_check.py'''
import sys, numpy as np
sys.path.insert(0, 'scripts'); sys.path.insert(0, 'ui/server')
import v27_stress as vs
from v27_stress import NF, EXTRA, N_COLS, FLOOR, act_head, input_index
import engine
ASC = NF + EXTRA.index('ascension')
D = 'model_objects/dev'
MODELS = {'10 epoch run, epoch 10': f'{D}/fnn_v27b_st_hp_gold_boss_asc_ep10/finetuning_epoch_9.pth',
          '40 epoch run, epoch 10': f'{D}/fnn_v27b_st_hp_gold_boss_asc_ep40/finetuning_epoch_9.pth',
          '40 epoch run, epoch 18': f'{D}/fnn_v27b_st_hp_gold_boss_asc_ep40/finetuning_epoch_17.pth',
          '40 epoch run, epoch 25': f'{D}/fnn_v27b_st_hp_gold_boss_asc_ep40/finetuning_epoch_24.pth',
          '40 epoch run, epoch 40': f'{D}/fnn_v27b_st_hp_gold_boss_asc_ep40/finetuning_epoch_39.pth',
          'pretrained, epoch 10': f'{D}/fnn_v27b_stpre4_hp_gold_boss_asc_ep10/finetuning_epoch_9.pth'}
E = engine.Engine(); info = E.registry['fnn_v27b_st_hp_gold_boss_asc_ep10']; idx = input_index(info)
rng = np.random.default_rng(0)
def sample(path, n_pick, a20_only = True, chunk = 2_000_000):
    m = np.memmap(path, dtype = np.int8, mode = 'r').reshape(-1, N_COLS)
    pick = np.sort(rng.choice(len(m), n_pick, replace = False)); out = []
    for a in range(0, len(pick), 100000):
        X = np.asarray(m[pick[a:a + 100000]]); out.append(X[X[:, ASC] >= 20])
    return np.concatenate(out)
tr = sample('data/training_data_v27b/finetuning/train/train.bin', 700000)
te = sample('data/training_data_v27b/finetuning/test/test.bin', len(tr) * 3 // 2 if False else 220000)
n = min(len(tr), len(te)); tr, te = tr[:n], te[rng.permutation(len(te))[:n]]
print('A20 rows: train', len(tr), 'test', len(te), flush = True)
def ll(p, y): p = np.clip(p, 1e-6, 1 - 1e-6); return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())
def ece(p, y, b = 15):
    e = 0.0
    for lo in np.linspace(0, 1, b + 1)[:-1]:
        s = (p >= lo) & (p < lo + 1 / b + (1e-9 if lo + 1 / b >= 1 else 0))
        if s.any(): e += s.mean() * abs(p[s].mean() - y[s].mean())
    return float(e)
def score(net, X):
    Z = np.concatenate([net.logits(X[a:a + 50000][:, :N_COLS - 5][:, idx].astype(np.float32)) for a in range(0, len(X), 50000)])
    h = act_head(X[:, FLOOR].astype(int)); lab = X[:, N_COLS - 5:]
    za = Z[np.arange(len(X)), h]; ya = lab[np.arange(len(X)), h]; ok = ya >= 0
    pa = 1 / (1 + np.exp(-za[ok])); ph = 1 / (1 + np.exp(-Z[:, 4])); yh = lab[:, 4]; okh = yh >= 0
    return ll(pa, ya[ok].astype(float)), ece(pa, ya[ok].astype(float)), ll(ph[okh], yh[okh].astype(float))
print(f"{'model':26s} {'act ll train':>12s} {'test':>7s} {'gap':>7s} | {'act ece train':>13s} {'test':>7s} | {'heart ll train':>14s} {'test':>7s} {'gap':>7s}")
for name, path in MODELS.items():
    net = engine.Net(path); a = score(net, tr); b = score(net, te)
    print(f'{name:26s} {a[0]:12.4f} {b[0]:7.4f} {b[0]-a[0]:7.4f} | {a[1]:13.4f} {b[1]:7.4f} | {a[2]:14.4f} {b[2]:7.4f} {b[2]-a[2]:7.4f}', flush = True)
