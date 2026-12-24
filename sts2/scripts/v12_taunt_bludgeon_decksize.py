"""Inference-only checks on V12 models: (A) Taunt / Bludgeon copy curves on mature decks incl. upgraded copies, (B) win rate vs deck size by character at A10.

  ../sts_cockpit_venv/bin/python -I scripts/v12_taunt_bludgeon_decksize.py --members runs/..s0,runs/..s1 --device cpu
Outputs data/bench/v12_copy_probe/: taunt_bludgeon_mature.csv, taunt_bludgeon_best_k.csv, upgrade_encoding.csv, decksize_a10.csv, decksize_a10.png
"""
import argparse, json, os, sys
import numpy as np, pandas as pd, scipy.sparse as sp, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import compare_v1_v5 as c, pretrain_finetune as pf, train_set as ts
from eval_v12 import load_member

D = "data"; OUT = f"{D}/bench/v12_copy_probe"
HEADS = ["beat_act1_boss", "beat_act2_boss", "win"]


def lg(p):
    p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--members", required=True); ap.add_argument("--device", default="cpu"); ap.add_argument("--ctx", type=int, default=300)
    a = ap.parse_args(); dev = torch.device(a.device)
    members = [load_member(m, dev) for m in a.members.split(",")]; vocab = members[0][1]
    n = len(vocab["cards"]); c0 = c.CARD_COL0; u0 = c0 + n
    ens = lambda X: np.mean([ts.predict(net, dev, X, surv=True) for net, _ in members], 0)
    sp_ = pd.read_csv(f"{D}/splits/split.csv.gz", usecols=["run_hash", "abandoned"]).set_index("run_hash")["abandoned"]
    mature, a10 = [], []
    for ch in pf.chunks(f"{D}/snapshots/test_all.csv.gz", 300_000):
        m = (ch["character"] == "CHARACTER.IRONCLAD") & (ch["floor"] >= 25) & (ch["floor"] <= 45)
        if m.any():
            mature.append(ch[m])
        k = (ch["ascension"] == 10) & (((ch["floor"] >= 16) & (ch["floor"] <= 19)) | ((ch["floor"] >= 32) & (ch["floor"] <= 35)))
        if k.any():
            a10.append(ch[k])
    mature = pd.concat(mature, ignore_index=True); a10 = pd.concat(a10, ignore_index=True)
    print("mature ironclad rows", len(mature), " A10 rows", len(a10), flush=True)

    # ---- A: mature-deck curves
    rng = np.random.default_rng(0); rows, best = [], []
    for card in ["TAUNT", "BLUDGEON"]:
        ci = vocab["cards"].index(card)
        has = mature["cards"].map(lambda t: card in t).values
        cand = np.flatnonzero(~has); sel = rng.choice(cand, min(a.ctx, len(cand)), replace=False)
        Xb = c.design(mature.iloc[sel].reset_index(drop=True), "V12", vocab, "ann").toarray(); L = len(sel)
        size = mature.iloc[sel]["cards"].map(len).values
        P = {}
        for k in range(0, 9):
            x = Xb.copy(); x[:, c0 + ci] = k; P[k] = ens(sp.csr_matrix(x))
        for h, head in enumerate(HEADS):
            z = {k: lg(P[k][:, h]).mean() for k in P}
            rows.append(dict(card=card, head=head, contexts=L, mean_deck_size=float(size.mean()), **{f"z{k}": z[k] for k in P}, **{f"m{k}": z[k] - z[k - 1] for k in range(1, 9)}))
        W = np.stack([P[k][:, 2] for k in range(9)], 1)   # contexts x k, win probability
        bk = W.argmax(1)
        best.append(dict(card=card, contexts=L, **{f"best_k_eq_{k}": float((bk == k).mean()) for k in range(9)}, share_best_k_ge_3=float((bk >= 3).mean()), share_best_k_ge_4=float((bk >= 4).mean()),
                         mean_win_k0=float(W[:, 0].mean()), mean_win_k1=float(W[:, 1].mean()), mean_win_k3=float(W[:, 3].mean()), mean_win_k5=float(W[:, 5].mean())))
        # ---- how copies / upgrades are encoded: 3 copies with 0,1,2,3 upgraded
        for tot in (3,):
            for nup in range(0, tot + 1):
                x = Xb.copy(); x[:, c0 + ci] = tot; x[:, u0 + ci] = nup
                p = ens(sp.csr_matrix(x))
                rows.append(dict(card=card, head="upgrade_encoding", contexts=L, copies=tot, upgraded=nup, **{f"mean_{h}": float(p[:, i].mean()) for i, h in enumerate(HEADS)}))
    pd.DataFrame([r for r in rows if r["head"] != "upgrade_encoding"]).to_csv(f"{OUT}/taunt_bludgeon_mature.csv", index=False)
    pd.DataFrame([r for r in rows if r["head"] == "upgrade_encoding"]).to_csv(f"{OUT}/upgrade_encoding.csv", index=False)
    pd.DataFrame(best).to_csv(f"{OUT}/taunt_bludgeon_best_k.csv", index=False)

    # ---- B: win rate vs deck size, A10
    X = c.design(a10, "V12", vocab, "ann"); a10["pred"] = ens(X)[:, 2]
    a10["size"] = a10["cards"].map(len); a10["band"] = np.where(a10["floor"] <= 19, "entering act 2 (floors 16-19)", "entering act 3 (floors 32-35)")
    a10["fin"] = a10["run_hash"].map(sp_).values == 0
    d = a10[a10["fin"] & (a10["win"] >= 0)].copy(); d["win"] = d["win"].astype(float)
    g = d.groupby(["band", "character", "size"]).agg(rows=("win", "size"), runs=("run_hash", "nunique"), observed=("win", "mean"), model=("pred", "mean")).reset_index()
    g.to_csv(f"{OUT}/decksize_a10.csv", index=False)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(14, 5.2), sharey=False)
    cols = dict(zip(c.CHARS, ["#c0392b", "#27ae60", "#2980b9", "#e67e22", "#8e44ad", "#7f8c8d"]))
    for ax, (band, gb) in zip(axs, g.groupby("band")):
        for chn, gc in gb.groupby("character"):
            gc = gc[gc["rows"] >= 150].sort_values("size")
            if len(gc) < 3:
                continue
            # smooth lightly: 3-point rolling weighted mean
            w = gc["rows"].values.astype(float); ob = gc["observed"].values; mo = gc["model"].values
            sm = lambda v: np.array([np.average(v[max(0, i - 1):i + 2], weights=w[max(0, i - 1):i + 2]) for i in range(len(v))])
            ax.plot(gc["size"], sm(ob), color=cols[chn], lw=2, label=chn.replace("CHARACTER.", "").title() + f" (n={int(gc['rows'].sum())})")
            ax.plot(gc["size"], sm(mo), color=cols[chn], lw=1.2, ls="--", alpha=.7)
        ax.set_title(band + ", A10"); ax.set_xlabel("deck size (cards)"); ax.set_ylabel("win rate of the run"); ax.grid(alpha=.25); ax.legend(fontsize=8)
    fig.suptitle("A10 held-out runs: win rate by deck size on arrival (solid observed, dashed model; bins with >=150 rows, 3-bin smoothing)", fontsize=10)
    fig.tight_layout(); fig.savefig(f"{OUT}/decksize_a10.png", dpi=140)
    print(pd.DataFrame(best).T.to_string()); print(pd.DataFrame([r for r in rows if r["head"] != "upgrade_encoding"])[["card", "head", "contexts", "mean_deck_size"] + [f"m{k}" for k in range(1, 9)]].round(3).to_string())
    print(pd.DataFrame([r for r in rows if r["head"] == "upgrade_encoding"]).round(4).to_string())


if __name__ == "__main__":
    main()
