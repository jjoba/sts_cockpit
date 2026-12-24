"""Copy-curve probe for V12 models (inference only, no training): what does the model say about holding k = 0..8 plain copies of a card?

  ../sts_cockpit_venv/bin/python -I scripts/v12_copy_probe.py --members runs/..s0,runs/..s1 [--ens-dir ensemble] --name v12_copy_probe [--ctx 100]

Contexts are real validation rows (cached V12 design matrix, floors 10 to 40) of a character that can hold the card, without the card. The card's count column is set to k and the
rows are scored by each member; the ensemble is the mean of the member probabilities (as in production), reported as log-odds. marginal_k = score(k) - score(k - 1), per head
(beat_act1_boss, beat_act2_boss, win).
Support: rows of the val matrix holding at least k copies (val is 10% of the runs, so train support is about 8x). cap = most copies held in >= MIN_VAL_ROWS val rows (190, about 1,500 train rows,
the copy_support.py bar). Outputs in model_objects/bench/<name>/: copy_curves.csv, summary.json, worst_cards.csv.
"""
import argparse, glob, json, os, sys
import numpy as np, pandas as pd, scipy.sparse as sp, torch

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import compare_v1_v5 as c
import train_set as ts
from eval_v12 import load_member

D = "data"; MAXK = 8; MIN_VAL_ROWS = 190; MIN_CHAR_SHARE = 0.03
HEADS = ["beat_act1_boss", "beat_act2_boss", "win"]


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--members", required=True); ap.add_argument("--name", default="v12_copy_probe"); ap.add_argument("--ctx", type=int, default=100)
    ap.add_argument("--device", default="auto"); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--cards", default="")
    a = ap.parse_args()
    dev = torch.device("mps" if a.device == "auto" and torch.backends.mps.is_available() else ("cpu" if a.device == "auto" else a.device))
    members = [load_member(m, dev) for m in a.members.split(",")]; vocab = members[0][1]
    n = len(vocab["cards"]); c0 = c.CARD_COL0; nch = len(c.CHARS)
    X = sp.load_npz(sorted(glob.glob(f"{D}/snapshots/cache/val_V12_*_X.npz"))[0]).tocsr()
    print("val matrix", X.shape, flush=True)
    cnt = X[:, c0:c0 + n].tocsc()
    floor = np.rint(np.asarray(X[:, nch].todense()).ravel() * 50).astype(int)
    char = np.asarray(X[:, :nch].argmax(1)).ravel()
    support = np.stack([np.asarray((cnt >= k).sum(0)).ravel() for k in range(1, MAXK + 2)], 1)   # [card, k-1]
    cap = np.array([max(1, int((support[i] >= MIN_VAL_ROWS).sum())) for i in range(n)])
    held = (cnt >= 1).tocsc()
    rng = np.random.default_rng(a.seed)
    inwin = (floor >= 10) & (floor <= 40)
    cards = [vocab["cards"].index(x) for x in a.cards.split(",")] if a.cards else range(n)
    recs, curves = [], []
    for ci in cards:
        has = np.asarray(held[:, ci].todense()).ravel() > 0
        chars = [ch for ch in range(nch) if (has & (char == ch)).sum() >= MIN_CHAR_SHARE * (char == ch).sum()]
        if not chars:
            continue
        cand = np.flatnonzero(inwin & ~has & np.isin(char, chars))
        if len(cand) < 50:
            continue
        sel = rng.choice(cand, min(a.ctx, len(cand)), replace=False)
        base = X[sel].toarray()
        xs = []
        for k in range(MAXK + 1):
            b = base.copy(); b[:, c0 + ci] = k; xs.append(b)
        Xk = sp.csr_matrix(np.concatenate(xs))
        P = np.stack([ts.predict(net, dev, Xk, surv=True) for net, _ in members])   # member, row, head
        L = len(sel)
        for nm, p in [(f"member{i}", P[i]) for i in range(len(members))] + [("ensemble", P.mean(0))]:
            z = logit(p).reshape(MAXK + 1, L, 3).mean(1)   # k, head
            for h, head in enumerate(HEADS):
                curves.append(dict(card=vocab["cards"][ci], model=nm, head=head, cap=int(cap[ci]), contexts=L, support_2=int(support[ci, 1]), support_3=int(support[ci, 2]),
                                   **{f"z{k}": float(z[k, h]) for k in range(MAXK + 1)}, **{f"m{k}": float(z[k, h] - z[k - 1, h]) for k in range(1, MAXK + 1)}))
        print(f"  {vocab['cards'][ci]} done ({len(curves)} rows)", flush=True)
    cur = pd.DataFrame(curves)
    out = f"{D}/bench/{a.name}"; os.makedirs(out, exist_ok=True)
    cur.to_csv(f"{out}/copy_curves.csv", index=False)

    summ = {}
    for (nm, head), g in cur.groupby(["model", "head"]):
        M = g[[f"m{k}" for k in range(1, MAXK + 1)]].values; cp = g["cap"].values
        a1 = np.array([M[i, cp[i]] for i in range(len(g)) if cp[i] < MAXK]); a2 = np.array([M[i, cp[i] + 1] for i in range(len(g)) if cp[i] + 1 < MAXK])
        inc_in = [M[i, k] - M[i, k - 1] > 0.05 for i in range(len(g)) for k in range(1, min(cp[i], MAXK))]
        inc_out = [M[i, k] - M[i, k - 1] > 0.05 for i in range(len(g)) for k in range(max(cp[i], 1), MAXK)]   # second difference beyond support
        summ[f"{nm}/{head}"] = dict(cards=len(g), mean_marginal={f"m{k}": float(np.nanmean(M[:, k - 1])) for k in range(1, MAXK + 1)},
                                    median_marginal={f"m{k}": float(np.nanmedian(M[:, k - 1])) for k in range(1, MAXK + 1)},
                                    cards_cap_below_8=int(len(a1)), mean_marginal_cap_plus_1=float(a1.mean()), share_cap_plus_1_above_0_02=float((a1 > 0.02).mean()), share_cap_plus_1_above_0_10=float((a1 > 0.10).mean()),
                                    mean_marginal_cap_plus_2=float(a2.mean()), share_cap_plus_2_above_0_02=float((a2 > 0.02).mean()),
                                    share_second_diff_up_in_support=float(np.mean(inc_in)) if inc_in else None, share_second_diff_up_beyond_support=float(np.mean(inc_out)),
                                    share_cards_total_gain_3_to_6_positive=float((M[:, 3:6].sum(1) > 0).mean()))
    json.dump(summ, open(f"{out}/summary.json", "w"), indent=1)
    w = cur[(cur["model"] == "ensemble") & (cur["head"] == "win")].copy()
    w["gain_cap_to_cap_plus_3"] = [sum(r[f"m{k}"] for k in range(r["cap"] + 1, min(r["cap"] + 3, MAXK) + 1)) for _, r in w.iterrows()]
    w.sort_values("gain_cap_to_cap_plus_3", ascending=False).to_csv(f"{out}/worst_cards.csv", index=False)
    print(json.dumps({k: v for k, v in summ.items() if k.startswith("ensemble")}, indent=1))


if __name__ == "__main__":
    main()
