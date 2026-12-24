"""Does training on every floor of every finetune run (data/snapshots/finetune_all.csv.gz) beat the 4 sampled floors per run?

  ../sts_cockpit_venv/bin/python scripts/lift_allrows.py ann        # tuned ANN settings (+ two larger ones, picked on val), 3 seeds
  ../sts_cockpit_venv/bin/python scripts/lift_allrows.py logistic   # logistic regression, C=0.3
  ../sts_cockpit_venv/bin/python scripts/lift_allrows.py report     # table next to the 4-row results of tune_v5.py

Same V5 inputs, vocabularies, validation rows (the 4 floors per run of the newest 10% of finetune runs) and test rows as tune_v5.py; only the training rows change.
  all rows       every floor of every training run (long runs give more rows than short ones)
  run-weighted   the same rows, each weighted 1 / (rows of its run) and scaled to mean 1, so every run counts once, as in the 4-per-run sample and in the test set
Logistic regression is fit on the training and validation runs (as in tune_v5.py); the ANN is trained on the training runs and stops on the validation rows.
"""
import os, sys, time
import numpy as np, pandas as pd, scipy.sparse as sp, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_v1_v5 as c
from sklearn.linear_model import LogisticRegression

D = "data"
ANN_CONFIGS = [dict(width=128, depth=2, dropout=0.5, wd=0.05, lr=3e-4, bs=512),     # tuned on 4 rows per run
               dict(width=256, depth=3, dropout=0.5, wd=0.01, lr=1e-3, bs=1024),
               dict(width=512, depth=2, dropout=0.1, wd=0.05, lr=3e-4, bs=1024)]


def stream_all(d, vocab, kind, cut):
    """Design matrix, labels, 'is validation run' and rows-per-run weights of every finetune_all row."""
    st = pd.read_csv(f"{D}/splits/split.csv.gz", usecols=["run_hash", "start_time"]).set_index("run_hash")["start_time"]
    Xs, Ys, runs, val = [], [], [], []
    for i, ch in enumerate(pd.read_csv(f"{D}/snapshots/finetune_all.csv.gz", chunksize=250_000, keep_default_na=False, dtype={"relics": str, "cards": str, "ups": str})):
        ch = ch[ch["character"].isin(c.CHARS)].reset_index(drop=True)
        for col in ["relics", "cards", "ups"]:
            ch[col] = ch[col].map(lambda x: tuple(x.split("|")) if x else ())
        Xs.append(c.design(ch, "V5", vocab, kind)); Ys.append(ch[c.HEADS].values.astype(np.int8))
        runs.append(ch["run_hash"].values); val.append((ch["run_hash"].map(st) > cut).values)
        print(f"  chunk {i}: {sum(len(r) for r in runs)} rows", flush=True)
    runs = np.concatenate(runs)
    codes, _ = pd.factorize(runs)
    w = 1.0 / np.bincount(codes)[codes]
    return sp.vstack(Xs).tocsr(), np.vstack(Ys), np.concatenate(val), w


def setup():
    torch.set_num_threads(os.cpu_count() or 4)
    d = c.load()
    vocab = {"relics": c.vocab_of(d["train"], "relics"), "cards": c.vocab_of(d["train"], "cards")}
    cut = d["finetune"].drop_duplicates("run_hash")["start_time"].quantile(0.9)
    return d, vocab, cut


def rows_for(model, head_names, Y, P, extra):
    out = []
    for h, n in enumerate(head_names):
        m = Y[:, h] >= 0
        out.append(dict(model=model, head=n, **c.metrics(Y[m, h], P[m, h]), **extra))
    return out


def run_logistic():
    d, vocab, cut = setup()
    X, Y, is_val, w = stream_all(d, vocab, "logit", cut)
    Xte, Yte = c.design(d["test"], "V5", vocab, "logit"), d["test"][c.HEADS].values
    print("rows", X.shape, flush=True)
    rows = []
    for name, sw in [("logistic_all_rows", None), ("logistic_all_rows_run_weighted", w * len(w) / w.sum())]:
        P = np.zeros((Xte.shape[0], 3)); t = time.time()
        for h in range(3):
            m = Y[:, h] >= 0
            P[:, h] = LogisticRegression(C=0.3, max_iter=500).fit(X[m], Y[m, h], sample_weight=None if sw is None else sw[m]).predict_proba(Xte)[:, 1]
            print(f"{name} head {h} done {time.time() - t:.0f}s", flush=True)
        rows += rows_for(name, c.HEADS, Yte, P, {})
        pd.DataFrame(rows).to_csv(f"{D}/lift_allrows_logistic.csv", index=False)


def run_ann():
    d, vocab, cut = setup()
    X, Y, is_val, w = stream_all(d, vocab, "ann", cut)
    tr = ~is_val
    Xtr, Ytr, wtr = X[tr], Y[tr], w[tr]
    wtr = wtr * len(wtr) / wtr.sum()
    del X
    Xva, Yva = c.design(d["val"], "V5", vocab, "ann"), d["val"][c.HEADS].values
    Xte, Yte = c.design(d["test"], "V5", vocab, "ann"), d["test"][c.HEADS].values
    print("train rows", Xtr.shape, flush=True)

    def run(cfg, seed, weights):
        t = time.time()
        P, ep, vl = c.fit_ann(Xtr, Ytr, Xva, Yva, Xte, seed, 15, bs=cfg["bs"], lr=cfg["lr"], width=cfg["width"], depth=cfg["depth"], dropout=cfg["dropout"], wd=cfg["wd"], patience=3, weights=weights)
        print(f"{cfg} seed {seed} {'weighted' if weights is not None else 'unweighted'}: best epoch {ep}, val {vl:.4f}, {time.time() - t:.0f}s", flush=True)
        return P, ep, vl

    screen = [(run(cfg, 0, None)[2], cfg) for cfg in ANN_CONFIGS]
    best = min(screen, key=lambda r: r[0])[1]
    print("config chosen on val (unweighted screen):", best, flush=True)
    rows = []
    for name, weights in [("ann_all_rows", None), ("ann_all_rows_run_weighted", wtr)]:
        for s in range(3):
            P, ep, vl = run(best, s, weights)
            rows += rows_for(name, c.HEADS, Yte, P, dict(seed=s, best_epoch=ep, val_log_loss=vl, config=str(best)))
            pd.DataFrame(rows).to_csv(f"{D}/lift_allrows_ann.csv", index=False)


def report():
    cols = ["log_loss", "auc", "ece", "brier", "precision", "recall", "f1"]
    four = pd.read_csv(f"{D}/tune_v5_test.csv").replace({"ann_tuned": "ann_4_rows", "logistic_tuned": "logistic_4_rows"})
    parts = [four] + [pd.read_csv(f"{D}/lift_allrows_{k}.csv") for k in ["ann", "logistic"] if os.path.exists(f"{D}/lift_allrows_{k}.csv")]
    df = pd.concat(parts)
    order = ["logistic_4_rows", "logistic_all_rows", "logistic_all_rows_run_weighted", "ann_4_rows", "ann_all_rows", "ann_all_rows_run_weighted"]
    with pd.option_context("display.width", 200, "display.float_format", "{:.4f}".format):
        for n in c.HEADS[::-1]:
            g = df[df["head"] == n].groupby("model")[cols].mean()
            print(f"\n== {n} test ==\n" + g.reindex([o for o in order if o in g.index]).to_string())


if __name__ == "__main__":
    {"ann": run_ann, "logistic": run_logistic, "report": report}[sys.argv[1]]()
