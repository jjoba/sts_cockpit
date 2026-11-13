'''
A20 only view of a finetuning folder that also holds lower ascension rows (process_data.py with FINETUNE_MIN_ASCENSION < 20), so the benches that read the train file
(interaction_bench.py combos and upgrades, head_effects.py) see the same A20 contexts for every model. Run from the project root:

    python scripts/make_a20_view.py training_data_v26_asc training_data_v26_asc_a20

The test file already holds A20 runs only (lower ascension runs are train only), so it is linked. The train file is copied with its A20 rows only (ascension column of layout.json).
'''
import json
import os
import sys

import numpy as np

ROOT = os.getcwd()
src, dst = sys.argv[1], sys.argv[2]
layout = json.load(open(f'{ROOT}/data/{src}/layout.json'))
n_cols = layout['n_base'] + len(layout['extra_cols']) + layout['n_labels']
asc_col = layout['n_base'] + layout['extra_cols'].index('ascension')

os.makedirs(f'{ROOT}/data/{dst}/finetuning/train', exist_ok = True)
os.makedirs(f'{ROOT}/data/{dst}/finetuning/test', exist_ok = True)
json.dump(layout, open(f'{ROOT}/data/{dst}/layout.json', 'w'))
t = f'{ROOT}/data/{dst}/finetuning/test/test.bin'
if os.path.lexists(t):
    os.remove(t)
os.symlink(f'{ROOT}/data/{src}/finetuning/test/test.bin', t)

data = np.memmap(f'{ROOT}/data/{src}/finetuning/train/train.bin', dtype = np.int8, mode = 'r').reshape(-1, n_cols)
kept = 0
with open(f'{ROOT}/data/{dst}/finetuning/train/train.bin', 'wb') as f:
    for i in range(0, len(data), 2_000_000):
        chunk = np.asarray(data[i:i + 2_000_000])
        chunk = chunk[chunk[:, asc_col] == 20]
        chunk.tofile(f)
        kept += len(chunk)
print(f'{kept} of {len(data)} train rows are A20')
