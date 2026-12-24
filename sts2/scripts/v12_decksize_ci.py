"""A10 observed win rate by deck size with run-clustered 95% CIs (no model needed; model means come from decksize_a10.csv). Output data/bench/v12_copy_probe/decksize_a10_ci.png/.csv"""
import os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import compare_v1_v5 as c, pretrain_finetune as pf
D = "data"; OUT = f"{D}/bench/v12_copy_probe"
sp_ = pd.read_csv(f"{D}/splits/split.csv.gz", usecols=["run_hash", "abandoned"]).set_index("run_hash")["abandoned"]
parts = []
for ch in pf.chunks(f"{D}/snapshots/test_all.csv.gz", 300_000):
    k = (ch["ascension"] == 10) & (((ch["floor"] >= 16) & (ch["floor"] <= 19)) | ((ch["floor"] >= 32) & (ch["floor"] <= 35)))
    parts.append(ch[k][["run_hash", "character", "floor", "cards", "win"]])
d = pd.concat(parts, ignore_index=True); d = d[(d["run_hash"].map(sp_).values == 0) & (d["win"] >= 0)].copy()
d["size"] = d["cards"].map(len); d["win"] = d["win"].astype(float)
d["band"] = np.where(d["floor"] <= 19, "entering act 2 (floors 16-19)", "entering act 3 (floors 32-35)")
rows = []
for (b, ch, s), g in d.groupby(["band", "character", "size"]):
    N = len(g); p = g["win"].mean(); r = (g["win"] - p).groupby(g["run_hash"].values).sum().values
    se = np.sqrt((r ** 2).sum()) / N; se = max(se, np.sqrt(p * (1 - p) / max(g["run_hash"].nunique(), 1)) * 0 + 1e-9)
    rows.append(dict(band=b, character=ch, size=s, rows=N, runs=g["run_hash"].nunique(), observed=p, lo=max(p - 1.96 * se, 0), hi=min(p + 1.96 * se, 1)))
R = pd.DataFrame(rows); R.to_csv(f"{OUT}/decksize_a10_ci.csv", index=False)
M = pd.read_csv(f"{OUT}/decksize_a10.csv")[["band", "character", "size", "model"]]; R = R.merge(M, on=["band", "character", "size"], how="left")
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
chars = [x for x in c.CHARS]; bands = sorted(R["band"].unique()); cols = ["#c0392b", "#27ae60", "#2980b9", "#e67e22", "#8e44ad", "#7f8c8d"]
fig, axs = plt.subplots(2, 6, figsize=(20, 7), sharex="row", sharey="row")
for i, b in enumerate(bands):
    for j, ch in enumerate(chars):
        ax = axs[i, j]; g = R[(R["band"] == b) & (R["character"] == ch) & (R["rows"] >= 150)].sort_values("size")
        ax.set_title(f"{ch.replace('CHARACTER.', '').title()}" + (f"  (n={int(g['rows'].sum())})" if len(g) else ""), fontsize=10)
        if len(g) < 2:
            ax.text(.5, .5, "too few rows", transform=ax.transAxes, ha="center", color="#888"); continue
        ax.fill_between(g["size"], g["lo"], g["hi"], color=cols[j], alpha=.22, lw=0); ax.plot(g["size"], g["observed"], color=cols[j], lw=1.8, marker="o", ms=3)
        ax.plot(g["size"], g["model"], color="k", lw=1, ls="--", alpha=.6); ax.grid(alpha=.25)
        if j == 0: ax.set_ylabel(b.split(" (")[0] + "\nwin rate of the run")
        if i == 1: ax.set_xlabel("deck size (cards)")
fig.suptitle("A10 held-out runs: observed win rate by deck size with run-clustered 95% CI (shaded), model mean dashed; bins with >=150 rows, no smoothing", fontsize=11)
fig.tight_layout(); fig.savefig(f"{OUT}/decksize_a10_ci.png", dpi=130)
print(R[R.rows >= 150].assign(w=lambda x: x.hi - x.lo).groupby("band")["w"].describe().round(3))
