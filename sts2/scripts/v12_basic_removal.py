"""Model's value of removing one Strike / Defend from real decks holding k copies of it (k = 1..6), vs removing a random non-basic card. Inference only.
Output data/bench/v12_copy_probe/basic_removal.csv/.png"""
import argparse, glob, json, os, sys
import numpy as np, pandas as pd, scipy.sparse as sp, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import compare_v1_v5 as c, train_set as ts
from eval_v12 import load_member
D = "data"; OUT = f"{D}/bench/v12_copy_probe"
ap = argparse.ArgumentParser(); ap.add_argument("--members", required=True); a = ap.parse_args()
dev = torch.device("cpu"); members = [load_member(m, dev) for m in a.members.split(",")]; vocab = members[0][1]; n = len(vocab["cards"]); c0 = c.CARD_COL0; u0 = c0 + n; nch = len(c.CHARS)
ens = lambda X: np.mean([ts.predict(net, dev, X, surv=True) for net, _ in members], 0)
X = sp.load_npz(sorted(glob.glob(f"{D}/snapshots/cache/val_V12_*_X.npz"))[0]).tocsr()
floor = np.rint(np.asarray(X[:, nch].todense()).ravel() * 50).astype(int); char = np.asarray(X[:, :nch].argmax(1)).ravel()
rng = np.random.default_rng(0); rows = []
basics = {i for i, k in enumerate(vocab["cards"]) if k.startswith(("STRIKE_", "DEFEND_"))}
for kind in ("STRIKE", "DEFEND"):
    for k in range(1, 7):
        sel = []
        for ch, chn in enumerate(c.CHARS):
            nm = f"{kind}_{chn.replace('CHARACTER.', '')}"
            if nm not in vocab["cards"]: continue
            ci = vocab["cards"].index(nm); col = np.asarray(X[:, c0 + ci].todense()).ravel()
            idx = np.flatnonzero((char == ch) & (col == k) & (floor >= 10) & (floor <= 45))
            if len(idx): sel.append((ci, rng.choice(idx, min(400, len(idx)), replace=False)))
        if not sel: continue
        base = np.concatenate([X[s].toarray() for _, s in sel]); cis = np.concatenate([[ci] * len(s) for ci, s in sel])
        p0 = ens(sp.csr_matrix(base))[:, 2]; r = np.arange(len(base))
        x1 = base.copy(); x1[r, c0 + cis] -= 1; x1[r, u0 + cis] = np.minimum(x1[r, u0 + cis], x1[r, c0 + cis])
        d_basic = ens(sp.csr_matrix(x1))[:, 2] - p0
        # remove a random non-basic card from the same decks
        x2 = base.copy(); ok = np.zeros(len(base), bool)
        for i in range(len(base)):
            held = [j for j in np.flatnonzero(base[i, c0:c0 + n] > 0) if j not in basics]
            if held:
                j = rng.choice(held); x2[i, c0 + j] -= 1; x2[i, u0 + j] = min(x2[i, u0 + j], x2[i, c0 + j]); ok[i] = True
        d_non = ens(sp.csr_matrix(x2))[:, 2] - p0
        rows.append(dict(card=kind, held=k, decks=len(base), remove_this_basic=float(d_basic.mean()), remove_random_nonbasic=float(d_non[ok].mean()),
                         share_removal_helps=float((d_basic > 0).mean())))
        print(rows[-1], flush=True)
df = pd.DataFrame(rows); df.to_csv(f"{OUT}/basic_removal.csv", index=False)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(8, 4.5))
for kind, col in [("STRIKE", "#c0392b"), ("DEFEND", "#2980b9")]:
    g = df[df["card"] == kind]; ax.plot(g["held"], g["remove_this_basic"] * 100, marker="o", color=col, label=f"remove one {kind.title()} (from k held)")
    ax.plot(g["held"], g["remove_random_nonbasic"] * 100, marker="s", ls="--", color=col, alpha=.5, label=f"remove a random non-basic (same decks)")
ax.axhline(0, color="k", lw=.6); ax.set_xlabel("copies of the basic card held before removal"); ax.set_ylabel("model win change (points)"); ax.legend(fontsize=8); ax.grid(alpha=.25)
ax.set_title("Model's value of removing a basic card, by how many copies are held"); fig.savefig(f"{OUT}/basic_removal.png", dpi=140, bbox_inches="tight")
