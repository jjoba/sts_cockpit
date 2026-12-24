"""V10 potion evaluation: does the model use potions, is it better for it, and how much can one potion move a prediction?

  ../sts_cockpit_venv/bin/python -I scripts/potion_eval.py --v10 runs/NAME --control runs/NAME [--other runs/NAME ...] [--device mps] [--out data/bench/v10_potion]

Test rows = every floor of every test run (data/snapshots/test_all.csv.gz), labels of finished runs only (-1 = no answer is dropped). Subsets by the potion state of the row:
  reliable = potions known (no inconsistent floor so far), masked = 'potions unknown' (compare_v1_v5.pot_block flag), holding = reliable and at least one potion, empty = reliable and none.
Per model, head and subset: log loss, AUC, ECE, Brier, precision / recall / F1 at 0.5 (compare_v1_v5.metrics). V10 minus control log loss gets a run-clustered bootstrap interval.
What-if (V10 only, reliable rows from floor 5 to 45, N_ROWS rows): win probability change when each potion in the vocabulary is added, when one held potion is swapped for another, and when the unknown flag
is switched on. The swing numbers are the promotion guard for potions (largest single-row change, p99 and mean of |change|).
"""
import argparse, json, os, sys
import numpy as np, pandas as pd, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_v1_v5 as c
import interaction_bench as ib
from set_net import milestone_logits

D = "data"
N_ROWS = 4000


def load_rows():
    r = pd.read_csv(f"{D}/snapshots/test_all.csv.gz", keep_default_na=False, dtype={"relics": str, "cards": str, "ups": str})
    for col in ["relics", "cards", "ups"]:
        r[col] = r[col].map(lambda x: tuple(x.split("|")) if x else ())
    return r[r["character"].isin(c.CHARS)].reset_index(drop=True)


def sig(z):
    return 1 / (1 + np.exp(-z))


def win_prob(m, X, df, dev, batch=8192):
    """win probability from a dense design matrix X (rows of df): the model's own head, as AnnModel.logits computes it"""
    out = []
    with torch.no_grad():
        for i in range(0, len(df), batch):
            o = m.net(torch.from_numpy(X[i:i + batch]).to(dev))
            if m.surv:
                sub = df.iloc[i:i + batch]
                fl = c.canonical_floor(sub["floor"].values, sub["act"].values, c.has_compass(sub)) if m.version in ("V7", "V8", "V9", "V10") else sub["floor"].values
                o = milestone_logits(o, torch.from_numpy(fl.astype(np.float32)).to(dev), m.p3b, asc=torch.from_numpy(sub["ascension"].values.astype(np.float32)).to(dev))
            out.append(sig(o.cpu().numpy().astype(np.float64))[:, 2])
    return np.concatenate(out)


def subsets(df, B):
    unk = np.asarray(B[:, -1].todense()).ravel() > 0
    npot = np.asarray(B[:, :-1].sum(1)).ravel()
    return {"all": np.ones(len(df), bool), "reliable": ~unk, "masked": unk, "holding": (~unk) & (npot > 0), "empty": (~unk) & (npot == 0)}


def cluster_boot(d, runs, reps=300, seed=0):
    """mean of d with a run-clustered bootstrap 95% interval"""
    codes, _ = pd.factorize(runs); n = codes.max() + 1
    s, k = np.bincount(codes, weights=d, minlength=n), np.bincount(codes, minlength=n)
    rng = np.random.default_rng(seed); est = []
    for _ in range(reps):
        i = rng.integers(0, n, n); est.append(s[i].sum() / k[i].sum())
    return d.mean(), np.percentile(est, 2.5), np.percentile(est, 97.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v10", required=True); ap.add_argument("--control", required=True); ap.add_argument("--other", nargs="*", default=[])
    ap.add_argument("--device", default="cpu"); ap.add_argument("--out", default=f"{D}/bench/v10_potion")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    df = load_rows(); B = c.pot_block(df); S = subsets(df, B)
    print(f"test rows {len(df)}: " + ", ".join(f"{k} {v.sum()}" for k, v in S.items()), flush=True)
    names = {"V10": a.v10, "control": a.control, **{os.path.basename(p): p for p in a.other}}
    models = {k: ib.AnnModel(f"model_objects/{p}.pt", a.device) for k, p in names.items()}
    P = {k: sig(m.logits(df)) for k, m in models.items()}
    rows = []
    losses = {}
    for h, head in enumerate(c.HEADS):
        y = df[head].values; ok = y >= 0
        for sname, msk in S.items():
            sel = ok & msk
            if sel.sum() < 100:
                continue
            for k in models:
                rows.append(dict(head=head, subset=sname, model=k, **c.metrics(y[sel].astype(float), P[k][sel, h])))
        for k in models:
            p = np.clip(P[k][:, h], 1e-6, 1 - 1e-6); losses[(head, k)] = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    res = pd.DataFrame(rows); res.to_csv(f"{a.out}/metrics.csv", index=False)
    pd.set_option("display.width", 200); pd.set_option("display.max_columns", 20)
    print(res.round(4).to_string(index=False))
    print("\nV10 minus control log loss (negative = V10 better), run-clustered 95% interval:")
    diff = []
    for h, head in enumerate(c.HEADS):
        y = df[head].values; ok = y >= 0
        for sname, msk in S.items():
            sel = ok & msk
            if sel.sum() < 100:
                continue
            m_, lo, hi = cluster_boot((losses[(head, "V10")] - losses[(head, "control")])[sel], df["run_hash"].values[sel])
            diff.append(dict(head=head, subset=sname, rows=int(sel.sum()), diff=m_, lo=lo, hi=hi)); print(f"  {head:15s} {sname:9s} rows {int(sel.sum()):8d}  {m_:+.5f}  [{lo:+.5f}, {hi:+.5f}]")
    pd.DataFrame(diff).to_csv(f"{a.out}/ll_diff.csv", index=False)

    # ---- what-if on the V10 model
    m = models["V10"]; net = m.net; vocab = c.pot_vocab(); nv = len(vocab)
    pool = np.flatnonzero(S["reliable"] & (df["floor"].values >= 5) & (df["floor"].values <= 45))
    idx = np.random.default_rng(0).choice(pool, min(N_ROWS, len(pool)), replace=False)
    sub = df.iloc[idx].reset_index(drop=True)
    X0 = c.design(sub, "V10", m.vocab, "ann").toarray().astype(np.float32); p0 = net.p0
    base = win_prob(m, X0, sub, m.dev)
    add = np.zeros((len(sub), nv))
    for j in range(nv):
        X = X0.copy(); X[:, p0 + j] += 1; add[:, j] = win_prob(m, X, sub, m.dev) - base
    X = X0.copy(); X[:, -1] = 1; X[:, p0:p0 + nv + 1] = 0; unk = win_prob(m, X, sub, m.dev) - base
    held = X0[:, p0:p0 + nv] > 0
    sw = []
    rng = np.random.default_rng(1)
    for i in np.flatnonzero(held.any(1)):
        a_ = rng.choice(np.flatnonzero(held[i])); b_ = rng.integers(0, nv)
        if b_ == a_:
            continue
        X = X0[i:i + 1].copy(); X[:, p0 + a_] -= 1; X[:, p0 + b_] += 1
        sw.append((i, a_, b_, win_prob(m, X, sub.iloc[[i]], m.dev)[0] - base[i]))
    swd = np.array([s[3] for s in sw])
    byp = pd.DataFrame(dict(potion=vocab, mean_change=add.mean(0), mean_abs=np.abs(add).mean(0), p99_abs=np.percentile(np.abs(add), 99, axis=0), max_abs=np.abs(add).max(0)))
    byp.sort_values("mean_abs", ascending=False).to_csv(f"{a.out}/potion_effects.csv", index=False)
    print(f"\nWhat-if on {len(sub)} reliable test rows (floors 5-45), change in win probability:")
    print(f"  add one potion (all {nv}):  mean |change| {np.abs(add).mean():.4f}  p99 {np.percentile(np.abs(add), 99):.4f}  largest {np.abs(add).max():.4f}")
    print(f"  swap one held potion for another ({len(swd)} swaps): mean |change| {np.abs(swd).mean():.4f}  p99 {np.percentile(np.abs(swd), 99):.4f}  largest {np.abs(swd).max():.4f}")
    print(f"  unknown flag on and potions cleared: mean {unk.mean():+.4f}  mean |change| {np.abs(unk).mean():.4f}")
    print("  potions by mean |change| when added:"); print(byp.sort_values("mean_abs", ascending=False).head(12).round(4).to_string(index=False))
    print("  most negative / most positive mean change:"); print(byp.sort_values("mean_change").iloc[[0, 1, 2, -3, -2, -1]].round(4).to_string(index=False))
    json.dump(dict(add_mean_abs=float(np.abs(add).mean()), add_p99=float(np.percentile(np.abs(add), 99)), add_max=float(np.abs(add).max()), swap_mean_abs=float(np.abs(swd).mean()), swap_p99=float(np.percentile(np.abs(swd), 99)),
                   swap_max=float(np.abs(swd).max()), unknown_flag_mean=float(unk.mean())), open(f"{a.out}/swing.json", "w"), indent=1)


if __name__ == "__main__":
    main()
