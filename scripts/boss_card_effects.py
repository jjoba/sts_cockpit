'''
Per act 1 boss effect of adding a card to Ironclad decks, from the act 1 head of a boss-input model. Run from the project root:

    python scripts/boss_card_effects.py model=fnn_v26_ft_mt_hp_gold_boss_fixrecipe_every4_b256_ep40 [data=training_data_v26] [name=v26_boss_cards]

Held-out Ironclad rows on floors 6-16 that do not hold the card get a plain copy of it; the boss columns are set to each act 1 boss in turn (the other acts hidden).
The effect is the mean change of the act 1 head's logit (headroom for the next boss fight), written to model_objects/bench/<name>/boss_card_effects.csv
'''
import os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import interaction_bench as ib
from head_effects import all_logits

opts = dict(a.split('=', 1) for a in sys.argv[1:])
ib.configure(opts.get('data', 'training_data_v26'))
net = ib.Net(opts['model']); net.use_layout()
out_dir = f"{ib.ROOT}/model_objects/bench/{opts.get('name', 'v26_boss_cards')}"; os.makedirs(out_dir, exist_ok = True)
test = ib.open_split('test')
X = np.asarray(test[:, :ib.N_FEATURES + ib.N_EXTRA])
floor, char = X[:, ib.FLOOR].astype(int), X[:, ib.CHAR_COL['ironclad']] > 0
m = np.flatnonzero(char & (floor >= 6) & (floor <= 16))
rng = np.random.default_rng(0)
base_all = X[rng.choice(m, 8000, replace = False)]
bcols = {b: ib.N_FEATURES + ib.EXTRA_COLS.index(f'boss_{b}') for b in ['guardian', 'hexaghost', 'slime']}
allb = [ib.N_FEATURES + ib.EXTRA_COLS.index(c) for c in ib.EXTRA_COLS if c.startswith('boss_')]
def with_boss(A, b):
    A = A.copy(); A[:, allb] = 0
    if b: A[:, bcols[b]] = 1
    return A
freq = {c: (X[m][:, ib.IDX[c]] > 0).mean() for c in ib.CARDS if not c.endswith('_u')}
cards = [c for c, f in freq.items() if f >= 0.02]
rows = []
for card in cards:
    plain, up = ib.item_cols(card)
    held = base_all[:, [plain] + ([up] if up is not None else [])].sum(1) > 0
    B = base_all[~held]
    if len(B) < 1000: continue
    A = B.copy(); A[:, plain] += 1
    row = {'card': card, 'freq': round(freq[card], 3), 'decks': len(B)}
    for b in [None, 'guardian', 'hexaghost', 'slime']:
        row[b or 'unknown'] = (all_logits(net, with_boss(A, b)) - all_logits(net, with_boss(B, b)))[:, 0].mean()
    rows.append(row)
df = pd.DataFrame(rows); df.to_csv(f'{out_dir}/boss_card_effects.csv', index = False)
print(len(df), 'cards')
