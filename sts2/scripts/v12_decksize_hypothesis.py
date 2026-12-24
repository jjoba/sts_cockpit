"""Does V12 under-penalize big decks? Inference only.
 (1) calibration residual (observed win - model win) by deck size within character x floor band (finished test runs, run-clustered se)
 (2) counterfactual: win change from adding one plain copy of a random card the character could hold (not held), and from removing one random non-basic card, by deck size
Outputs data/bench/v12_copy_probe/decksize_residual.csv, decksize_marginal.csv, decksize_hypothesis.png"""
import argparse, os, sys
import numpy as np, pandas as pd, scipy.sparse as sp, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import compare_v1_v5 as c, pretrain_finetune as pf, train_set as ts
from eval_v12 import load_member
D = "data"; OUT = f"{D}/bench/v12_copy_probe"
ap = argparse.ArgumentParser(); ap.add_argument("--members", required=True); ap.add_argument("--frac", type=float, default=0.12); a = ap.parse_args()
dev = torch.device("cpu"); members = [load_member(m, dev) for m in a.members.split(",")]; vocab = members[0][1]; n = len(vocab["cards"]); c0 = c.CARD_COL0
ens = lambda X: np.mean([ts.predict(net, dev, X, surv=True) for net, _ in members], 0)[:, 2]
sp_ = pd.read_csv(f"{D}/splits/split.csv.gz", usecols=["run_hash", "abandoned"]).set_index("run_hash")["abandoned"]
rng = np.random.default_rng(0)
parts = [ch[(ch["floor"] >= 10) & (ch["floor"] <= 45)].sample(frac=a.frac, random_state=1) for ch in pf.chunks(f"{D}/snapshots/test_all.csv.gz", 300_000)]
d = pd.concat(parts, ignore_index=True); d = d[(d["run_hash"].map(sp_).values == 0) & (d["win"] >= 0)].reset_index(drop=True)
d["size"] = d["cards"].map(len); print("rows", len(d), flush=True)
# card pools per character: cards held in >= 3% of that character's rows
chars = d["character"].values; pools = {}
for ch in c.CHARS:
    m = chars == ch
    cnt = pd.Series([x for t in d["cards"][m] for x in set(t)]).value_counts() if m.any() else pd.Series(dtype=int)
    pools[ch] = [vocab["cards"].index(k) for k, v in cnt.items() if v >= 0.03 * m.sum() and k in vocab["cards"]]
basic = {i for i, k in enumerate(vocab["cards"]) if k.startswith(("STRIKE_", "DEFEND_"))}
base, add, rem = np.zeros(len(d)), np.zeros(len(d)), np.full(len(d), np.nan)
for i in range(0, len(d), 20000):
    part = d.iloc[i:i + 20000].reset_index(drop=True)
    X = c.design(part, "V12", vocab, "ann").toarray()
    base[i:i + len(part)] = ens(sp.csr_matrix(X))
    xa = X.copy(); xr = X.copy(); ok = np.zeros(len(part), bool)
    for r in range(len(part)):
        pool = [k for k in pools[part["character"].iat[r]] if X[r, c0 + k] == 0]
        if pool:
            xa[r, c0 + rng.choice(pool)] += 1
        held = [k for k in np.flatnonzero(X[r, c0:c0 + n] > 0) if k not in basic]
        if held:
            k = rng.choice(held); xr[r, c0 + k] -= 1; xr[r, c0 + n + k] = min(xr[r, c0 + n + k], xr[r, c0 + k]); ok[r] = True
    add[i:i + len(part)] = ens(sp.csr_matrix(xa)) - base[i:i + len(part)]
    pr = ens(sp.csr_matrix(xr)) - base[i:i + len(part)]; pr[~ok] = np.nan; rem[i:i + len(part)] = pr
    print(f"  {i + len(part)}/{len(d)}", flush=True)
d["pred"] = base; d["obs"] = d["win"].astype(float); d["resid"] = d["obs"] - d["pred"]; d["add"] = add; d["remove"] = rem
d["fband"] = pd.cut(d["floor"], [9, 17, 33, 45], labels=["floors 10-17", "floors 18-33", "floors 34-45"])
# size relative to the character x floor-band median so 'big' means big for the moment
d["rel"] = d["size"] - d.groupby(["character", "fband"], observed=True)["size"].transform("median")
d["relbin"] = pd.cut(d["rel"], [-99, -6, -3, -1, 1, 3, 6, 99], labels=["<=-6", "-5..-3", "-2..-1", "0 (+-1)", "+2..+3", "+4..+6", ">=+7"]).astype(str)
d["relbin"] = pd.Categorical(d["relbin"], ["<=-6", "-5..-3", "-2..-1", "0 (+-1)", "+2..+3", "+4..+6", ">=+7"])
def agg(g):
    runs = g["run_hash"].values; r = g["resid"].values
    s = pd.Series(r).groupby(runs).sum().values; se = np.sqrt((s ** 2).sum()) / len(g)
    return pd.Series(dict(rows=len(g), mean_size=g["size"].mean(), observed=g["obs"].mean(), model=g["pred"].mean(), resid=r.mean(), resid_se=se, add_random_card=g["add"].mean(), remove_random_card=g["remove"].mean()))
res = d.groupby("relbin", observed=True).apply(agg, include_groups=False).reset_index(); res.to_csv(f"{OUT}/decksize_residual_by_relsize.csv", index=False)
res2 = d.groupby(["fband", "relbin"], observed=True).apply(agg, include_groups=False).reset_index(); res2.to_csv(f"{OUT}/decksize_residual_by_band.csv", index=False)
res3 = d.groupby(["character", "relbin"], observed=True).apply(agg, include_groups=False).reset_index(); res3.to_csv(f"{OUT}/decksize_residual_by_character.csv", index=False)
pd.set_option("display.width", 220)
print(res.round(4).to_string(index=False)); print(res2.round(4).to_string(index=False))
d["sizebin"] = pd.cut(d["size"], [0, 15, 18, 21, 24, 27, 30, 99]); r4 = d.groupby("sizebin", observed=True).apply(agg, include_groups=False).reset_index(); print(r4.round(4).to_string(index=False)); r4.to_csv(f"{OUT}/decksize_residual_by_abs.csv", index=False)
