import sys, os, numpy as np, pandas as pd
sys.path.insert(0, '/Users/johnjoba/local_git_repos/sts_cockpit/scripts')
import interaction_bench as ib
from head_effects import all_logits
sig = lambda z: 1 / (1 + np.exp(-z))
ib.configure(os.environ.get('DATA', 'training_data_v24'))
net = ib.Net(os.environ.get('MODEL', 'fnn_v25_alpha_beta_mt_hp_gold_flip_synthetic')) # MODEL and DATA (a folder with the model's extra columns) as env variables
OUT = sys.argv[1]
NF = ib.N_FEATURES
cards = [c for c in ib.CARDS if not c.endswith('_u')]
cardset = [c for c in cards if c in ib.IDX]
plain = np.array([ib.IDX[c] for c in cardset]); up = np.array([ib.IDX.get(c + '_u', -1) for c in cardset])

# A. training support by total copies (plain + upgraded)
tr = ib.open_split('train'); n = len(tr)
hist = np.zeros((len(cardset), 9), dtype = np.int64)
shock_rows = {'n': np.zeros(9), 'heart_n': np.zeros(9), 'heart_y': np.zeros(9), 'act1_n': np.zeros(9), 'act1_y': np.zeros(9)}
sh = cardset.index('shockwave')
for lo in range(0, n, 500000):
    x = np.asarray(tr[lo:lo + 500000])
    tot = x[:, plain].astype(np.int16) + np.where(up >= 0, x[:, np.maximum(up, 0)], 0).astype(np.int16)
    tot = np.minimum(tot, 8)
    for j in range(len(cardset)):
        hist[j] += np.bincount(tot[:, j], minlength = 9)
    k = tot[:, sh]; lab = x[:, NF + ib.N_EXTRA:]
    for name, col in [('heart', 4), ('act1', 0)]:
        m = lab[:, col] >= 0
        shock_rows[name + '_n'] += np.bincount(k[m], minlength = 9); shock_rows[name + '_y'] += np.bincount(k[m], weights = lab[m, col], minlength = 9)
    shock_rows['n'] += np.bincount(k, minlength = 9)
pd.DataFrame(hist, index = cardset, columns = [f'rows_{i}copies' for i in range(9)]).to_csv(f'{OUT}/support.csv')
print('Shockwave training rows by copies', shock_rows['n'].astype(int).tolist())
print('observed Heart rate by copies', (shock_rows['heart_y'] / np.maximum(shock_rows['heart_n'], 1)).round(4).tolist(), shock_rows['heart_n'].astype(int).tolist())
print('observed act1 boss rate by copies', (shock_rows['act1_y'] / np.maximum(shock_rows['act1_n'], 1)).round(4).tolist(), shock_rows['act1_n'].astype(int).tolist())

# B. model curves on held-out decks
te = ib.open_split('test'); r = np.asarray(te[:1500000])
fl = r[:, ib.FLOOR]
freq, owner = ib.common_cards()
rows_by_char = {c: r[(r[:, ib.CHAR_COL[c]] == 1) & (fl >= 5) & (fl <= 40)] for c in ib.CHARS}
rng = np.random.default_rng(0)
def ctx(char_idx_list, k = 2000, floors = (5, 40)):
    out = []
    for c in char_idx_list:
        d = rows_by_char[ib.CHARS[c]]; d = d[(d[:, ib.FLOOR] >= floors[0]) & (d[:, ib.FLOOR] <= floors[1])]
        out.append(d)
    d = np.concatenate(out); return d[rng.choice(len(d), min(k, len(d)), replace = False)].copy()
def tot_copies(d, name):
    return d[:, ib.IDX[name]].astype(int) + (d[:, ib.IDX[name + '_u']].astype(int) if name + '_u' in ib.IDX else 0)

def curve(d, name, maxk = 10, upgraded = False):
    col = ib.IDX[name + '_u'] if upgraded else ib.IDX[name]
    res = []
    x = d.copy()
    for k in range(maxk + 1):
        z = all_logits(net, x)
        res.append(sig(z).mean(0))
        x[:, col] += 1
    return np.array(res)

d = ctx([1])  # Ironclad
d = d[tot_copies(d, 'shockwave') == 0]
c = curve(d, 'shockwave')
print('\nShockwave, Ironclad decks without it (n=%d): mean predicted probability after adding k plain copies' % len(d))
tab = pd.DataFrame(c, columns = ['act1', 'act2', 'act3', 'act3b', 'heart']); tab.index.name = 'copies'
print((tab * 100).round(2).to_string())
print('marginal (points) of the kth copy'); print((tab.diff() * 100).round(2).iloc[1:].to_string())
cu = curve(d, 'shockwave', upgraded = True)
tabu = pd.DataFrame(cu, columns = tab.columns); tabu.index.name = 'copies'
print('\nsame with upgraded copies (marginal points)'); print((tabu.diff() * 100).round(2).iloc[1:].to_string())
tab.to_csv(f'{OUT}/shockwave_plain_curve.csv'); tabu.to_csv(f'{OUT}/shockwave_upgraded_curve.csv')

# upgrade of an existing copy as the number of already upgraded copies grows: deck with 2 copies, 0/1/2 upgraded
base = d.copy(); base[:, ib.IDX['shockwave']] += 2
rowsU = []
for up_n in range(3):
    x = base.copy(); x[:, ib.IDX['shockwave']] -= up_n; x[:, ib.IDX['shockwave_u']] += up_n
    rowsU.append(sig(all_logits(net, x)).mean(0))
print('\n2 copies of Shockwave, k of them upgraded (probability %):'); print((pd.DataFrame(rowsU, columns = tab.columns) * 100).round(2).to_string())

# C. all cards: marginal effect of the kth plain copy, Heart head and act 1 head
sup = pd.DataFrame(hist, index = cardset)
out = []
for j, name in enumerate(cardset):
    if hist[j, 1:].sum() < 5000:
        continue
    chars = [i for i in range(4) if freq[ib.CHARS[i]][ib.IDX[name]] >= 0.02] or [0, 1, 2, 3]
    dd = ctx(chars, 800); dd = dd[tot_copies(dd, name) == 0]
    if len(dd) < 200:
        continue
    cc = curve(dd, name, 8)
    m = np.diff(cc, axis = 0) * 100
    out.append({'card': name, 'rows_with_1plus': int(hist[j, 1:].sum()), 'rows_3plus': int(hist[j, 3:].sum()), 'rows_5plus': int(hist[j, 5:].sum()),
                **{f'heart_marg_{k}': m[k - 1, 4] for k in range(1, 9)}, **{f'act1_marg_{k}': m[k - 1, 0] for k in range(1, 9)}})
df = pd.DataFrame(out); df.to_csv(f'{OUT}/all_cards_marginals.csv', index = False)
print('\ncards scanned', len(df))
for head in ['heart', 'act1']:
    pos4 = df[(df[f'{head}_marg_4'] > 0.05) & (df.rows_3plus < 2000)]
    print(f'\n{head}: cards where the 4th plain copy still adds > 0.05 points and under 2,000 training rows have 3+ copies: {len(pos4)} of {len(df)}')
    print(pos4.sort_values(f'{head}_marg_4', ascending = False).head(15)[['card', 'rows_with_1plus', 'rows_3plus', f'{head}_marg_1', f'{head}_marg_2', f'{head}_marg_3', f'{head}_marg_4', f'{head}_marg_6', f'{head}_marg_8']].round(2).to_string(index = False))
    allpos = df[(df[f'{head}_marg_6'] > 0)]
    print(f'{head}: cards whose 6th copy still adds a positive amount: {len(allpos)} of {len(df)}')
