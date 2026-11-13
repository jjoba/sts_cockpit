'''
How many copies of a card (and how many upgraded copies) the training data covers. Run from the project root:

    python ui/server/build_copy_support.py

Counts the finetuning training rows of data/training_data_v24 by the number of copies of each card in the deck (plain + upgraded) and by the number of upgraded copies, and keeps,
for each card, the largest count n (contiguous from 1) that has at least MIN_ROWS rows. Writes ui/server/data/copy_caps.json as {column: [max copies, max upgraded copies]} for the
cards where either is below 8 (counts are clipped at 8). Only common, uncommon and rare cards are capped: curses, starter cards, status cards and the rest are left alone, because
for a card that hurts an extra copy should cost something, not nothing. A cap is at least 1 copy and 1 upgraded copy, so a rare card is never dropped from the score. The server scores a deck with the copies beyond these caps
left out (see engine.Engine.predict), because the models extrapolate the effect of a duplicate linearly where there is no data: see model_objects/bench/duplicate_effects.
'''

import json
import os

import numpy as np

ROOT = os.getcwd()
MIN_ROWS = 1000
DATA = f'{ROOT}/data/training_data_v24'
CARDS = [l.strip() for l in open(f'{ROOT}/data/master_lists/master_card_list.txt')]
RELICS = [l.strip() for l in open(f'{ROOT}/data/master_lists/master_relic_list.txt')]
N_FEATURES = len(CARDS) + len(RELICS) + 5
IDX = {n: i for i, n in enumerate(CARDS + RELICS + ['floor', 'defect', 'ironclad', 'the_silent', 'watcher'])}

def cap(rows):
    n = 0
    while n < 8 and rows[n + 1] >= MIN_ROWS:
        n += 1
    return n

if __name__ == '__main__':
    n_cols = N_FEATURES + len(json.load(open(f'{DATA}/layout.json'))['extra_cols']) + 5
    bins = np.memmap(f'{DATA}/finetuning/train/train.bin', dtype = np.int8, mode = 'r').reshape(-1, n_cols)
    base = [c for c in CARDS if not c.endswith('_u') and c + '_u' in IDX]
    plain, up = np.array([IDX[c] for c in base]), np.array([IDX[c + '_u'] for c in base])
    total_rows, up_rows = np.zeros((len(base), 9), dtype = np.int64), np.zeros((len(base), 9), dtype = np.int64)
    for lo in range(0, len(bins), 500000):
        x = np.asarray(bins[lo:lo + 500000])
        u = np.minimum(x[:, up].astype(np.int16), 8)
        t = np.minimum(x[:, plain].astype(np.int16) + u, 8)
        for j in range(len(base)):
            total_rows[j] += np.bincount(t[:, j], minlength = 9)
            up_rows[j] += np.bincount(u[:, j], minlength = 9)
    rewardable = {x['column'] for x in json.load(open(f'{ROOT}/ui/server/data/cards.json')) if x.get('rarity') in ('common', 'uncommon', 'rare') and x.get('type') in ('attack', 'skill', 'power')}
    caps = {}
    for j, c in enumerate(base):
        if c not in rewardable:
            continue
        ct = max(1, cap(total_rows[j]))
        cu = min(ct, max(1, cap(up_rows[j])))
        if ct < 8 or cu < 8:
            caps[c] = [ct, cu]
    json.dump({'min_rows': MIN_ROWS, 'caps': caps}, open(f'{ROOT}/ui/server/data/copy_caps.json', 'w'), indent = 0)
    print(f'{len(caps)} of {len(base)} cards capped; Shockwave', caps.get('shockwave'), 'Inflame', caps.get('inflame'), 'Corruption', caps.get('corruption'))
