"""Bludgeon copy curve in decks that already hold an upgraded Bludgeon (the user's observation: curve peaks at 4-6 copies, drops, rises again). Inference only.
Outputs data/bench/v12_copy_probe/bludgeon_upgraded_curve.csv/.png"""
import argparse, os, sys
import numpy as np, pandas as pd, scipy.sparse as sp, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import compare_v1_v5 as c, pretrain_finetune as pf, train_set as ts
from eval_v12 import load_member
D = "data"; OUT = f"{D}/bench/v12_copy_probe"
ap = argparse.ArgumentParser(); ap.add_argument("--members", required=True); a = ap.parse_args()
dev = torch.device("cpu"); members = [load_member(m, dev) for m in a.members.split(",")]; vocab = members[0][1]; n = len(vocab["cards"]); c0 = c.CARD_COL0; u0 = c0 + n
ci = vocab["cards"].index("BLUDGEON")
ens = lambda X: np.mean([ts.predict(net, dev, X, surv=True) for net, _ in members], 0)[:, 2]
parts = []
for ch in pf.chunks(f"{D}/snapshots/test_all.csv.gz", 300_000):
    m = (ch["character"] == "CHARACTER.IRONCLAD") & (ch["floor"] >= 28) & (ch["floor"] <= 45)
    ch = ch[m]; ch = ch[ch["cards"].map(lambda t: "BLUDGEON" in t) & ch["ups"].map(lambda t: "BLUDGEON" in t)]
    parts.append(ch)
up = pd.concat(parts, ignore_index=True); up = up.drop_duplicates("run_hash").reset_index(drop=True)
print("decks with an upgraded Bludgeon, floor 28-45:", len(up), flush=True)
rows = []
for lab, df, mode in [("upgraded Bludgeon held (act 3)", up, "keep_up")]:
    X = c.design(df, "V12", vocab, "ann").toarray()
    for k in range(1, 10):
        for variant in ("extra copies plain", "all copies upgraded"):
            x = X.copy(); x[:, c0 + ci] = k; x[:, u0 + ci] = np.minimum(x[:, u0 + ci], k) if variant == "extra copies plain" else k
            rows.append(dict(group=lab, variant=variant, copies=k, win=float(ens(sp.csr_matrix(x)).mean()), n=len(df)))
pd.DataFrame(rows).to_csv(f"{OUT}/bludgeon_upgraded_curve.csv", index=False)
print(pd.DataFrame(rows).pivot(index="copies", columns="variant", values="win").round(4))
