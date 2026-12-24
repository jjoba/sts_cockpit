'''
Adds the metrics of the averaging option (engine.ENSEMBLE_ID) to data/metrics.json without rerunning build_metrics.py: the Heart head of every member is scored on the same
test file, the probabilities are averaged and the same metrics are computed (log loss, AUC, ECE, Brier, precision, recall and F1 at 0.5). Run from the project root:
    python ui/server/build_ensemble_metrics.py
'''
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import engine
from build_metrics import CHUNK, DATA, HERE, metrics

def main():
    layout = json.load(open(f'{DATA}/layout.json'))
    extra_cols = layout['extra_cols']
    n_cols = layout['n_base'] + len(extra_cols) + layout['n_labels']
    data = np.memmap(f'{DATA}/finetuning/test/test.bin', dtype = np.int8, mode = 'r').reshape(-1, n_cols)
    y = np.asarray(data[:, -1]).astype(np.int8)
    E = engine.Engine()
    probs = []
    for name in engine.ENSEMBLE_MEMBERS:
        info = E.registry[name]
        idx = list(range(layout['n_base'])) + [layout['n_base'] + extra_cols.index(c) for c in info['extras']]
        net = E.net(name)
        z = np.concatenate([net.logits(np.asarray(data[a:a + CHUNK][:, idx]).astype(np.float32))[:, -1] for a in range(0, len(data), CHUNK)])
        probs.append(1 / (1 + np.exp(-z)))
        print(name, {k: round(v, 5) for k, v in metrics(y, probs[-1]).items() if k in ('log_loss', 'auc')}, flush = True)
    m = metrics(y, np.mean(probs, axis = 0))
    print('ensemble', {k: round(v, 5) for k, v in m.items()})
    path = f'{HERE}/data/metrics.json'
    file = json.load(open(path))
    file['models'][engine.ENSEMBLE_ID] = m
    json.dump(file, open(path, 'w'), indent = 1)

if __name__ == '__main__':
    main()
