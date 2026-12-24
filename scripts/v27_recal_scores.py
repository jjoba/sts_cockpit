'''Add fnn_v26_final_recal to scores_<tag>.npz: v26_final logits mapped by a per (head, act head of the row) scale and shift fitted on a random half of the all floor test rows
(same fit as v27_compare.py). Removal deltas are scaled by the row's scale. Writes scores_<tag>r.npz.   usage: python scripts/v27_recal_scores.py [tag=cmp]'''
import sys, numpy as np
import v27_stress as vs
from v27_compare import fit_recal, FULL, V26
from v27_stress import act_head, FLOOR, open_test
tag = (sys.argv[1] if len(sys.argv) > 1 else 'cmp').split('=')[-1]
test = open_test(); lab = np.asarray(test[:, -5:]); floor = np.asarray(test[:, FLOOR]).astype(int)
fit = np.random.default_rng(0).random(len(test)) < 0.5
Z = np.load(f'{FULL}/{V26}.npy').astype(np.float32); head = act_head(floor)
ab = {}
for h in range(5):
    for k in (0, 1, 2, 4):
        m = (head == k) & (lab[:, h] >= 0) & fit
        ab[(h, k)] = fit_recal(Z[m, h], lab[m, h].astype(float))
print({f'{vs.HEADS[h]}|{k}': (round(float(a), 3), round(float(b), 3)) for (h, k), (a, b) in ab.items()})
S = dict(np.load(f'{vs.OUT}/scores_{tag}.npz', allow_pickle = True)); names = list(S['models']); i = names.index(V26)
st = np.load(f'{vs.OUT}/strata.npz')
def ab_rows(fl):
    k = act_head(fl); A = np.zeros((len(fl), 5), np.float32); B = A.copy()
    for (h, kk), (a, b) in ab.items(): m = k == kk; A[m, h], B[m, h] = a, b
    return A, B
for key in [x for x in S if x.startswith('logit_') and x != 'logit_case']:
    k = key[6:]; fl = st['floor'][S['rows_' + k]]; A, B = ab_rows(fl)
    S[key] = np.concatenate([S[key], (A * S[key][i] + B)[None].astype(np.float32)])
    if 'delta_' + k in S:
        n = S['delta_' + k].shape[1]; S['delta_' + k] = np.concatenate([S['delta_' + k], (S['delta_' + k][i] * A[:n, None, :]).astype(np.float16)[None]])
# case study row: floor 20 -> act head 1
A = np.array([ab[(h, 1)][0] for h in range(5)], np.float32); B = np.array([ab[(h, 1)][1] for h in range(5)], np.float32)
S['logit_case'] = np.concatenate([S['logit_case'], (A * S['logit_case'][i] + B)[None]]); S['case_delta'] = np.concatenate([S['case_delta'], (S['case_delta'][i] * A)[None]])
S['models'] = np.array(names + [V26 + '_recal']); S['heads_trained'] = np.concatenate([S['heads_trained'], S['heads_trained'][i:i + 1]])
np.savez(f'{vs.OUT}/scores_{tag}r.npz', **S); print('saved', tag + 'r')
