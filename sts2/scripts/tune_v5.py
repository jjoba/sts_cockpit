"""Tune the V5 (all features) models of compare_v1_v5.py. Every choice is made on the validation rows (newest 10% of finetune runs); test is only scored for the chosen settings.

  ../sts_cockpit_venv/bin/python scripts/tune_v5.py [--configs 20] [--epochs 15]

  Logistic: C in a grid, fit on train, scored on val; the winner is refit on train + val.
  ANN: stage 1 = random search (width, depth, dropout, weight decay, lr, batch size), 1 seed each, early stopping (patience 3);
       stage 2 = the best 3 settings by val log loss, 3 seeds each; the setting with the best mean val log loss is reported on test.
  Val log loss = mean over the three heads (milestone heads included).
"""
import argparse, json, os, sys, time
import numpy as np, pandas as pd, scipy.sparse as sp, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_v1_v5 as c
from sklearn.linear_model import LogisticRegression

D = "data"
SPACE = dict(width=[128, 256, 512], depth=[2, 3, 4], dropout=[0.1, 0.3, 0.5], wd=[1e-4, 1e-3, 1e-2, 5e-2], lr=[3e-4, 1e-3, 2e-3], bs=[512, 1024, 2048])


def val_loss(P, Y):
    return float(np.mean([c.metrics(Y[Y[:, h] >= 0, h], P[Y[:, h] >= 0, h])["log_loss"] for h in range(len(c.HEADS))]))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--configs", type=int, default=20); ap.add_argument("--epochs", type=int, default=15)
    a = ap.parse_args()
    torch.set_num_threads(os.cpu_count() or 4)
    d = c.load()
    vocab = {"relics": c.vocab_of(d["train"], "relics"), "cards": c.vocab_of(d["train"], "cards")}
    Y = {k: d[k][c.HEADS].values for k in ["train", "val", "test"]}
    out = {}

    # logistic
    Xl = {k: c.design(d[k], "V5", vocab, "logit") for k in ["train", "val", "test"]}
    rows = []
    for C in [0.01, 0.03, 0.1, 0.3, 1.0, 3.0]:
        P = np.zeros((Xl["val"].shape[0], 3))
        for h in range(3):
            m = Y["train"][:, h] >= 0
            P[:, h] = LogisticRegression(C=C, max_iter=1000).fit(Xl["train"][m], Y["train"][m, h]).predict_proba(Xl["val"])[:, 1]
        rows.append((C, val_loss(P, Y["val"]))); print(f"logistic C={C}: val log loss {rows[-1][1]:.4f}", flush=True)
    bestC = min(rows, key=lambda r: r[1])[0]
    Xfull, Yfull = sp.vstack([Xl["train"], Xl["val"]]).tocsr(), np.vstack([Y["train"], Y["val"]])
    Plog = np.zeros((Xl["test"].shape[0], 3))
    for h in range(3):
        m = Yfull[:, h] >= 0
        Plog[:, h] = LogisticRegression(C=bestC, max_iter=1000).fit(Xfull[m], Yfull[m, h]).predict_proba(Xl["test"])[:, 1]
    out["logistic"] = dict(C=bestC, grid=rows, test={n: c.metrics(Y["test"][Y["test"][:, h] >= 0, h], Plog[Y["test"][:, h] >= 0, h]) for h, n in enumerate(c.HEADS)})

    # ANN
    Xa = {k: c.design(d[k], "V5", vocab, "ann") for k in ["train", "val", "test"]}
    rng = np.random.default_rng(0)
    cfgs = [{k: SPACE[k][rng.integers(len(SPACE[k]))] for k in SPACE} for _ in range(a.configs)]
    cfgs.insert(0, dict(width=256, depth=4, dropout=0.1, wd=1e-4, lr=2e-3, bs=1024))  # the untuned setting, for reference
    res = []
    def run(cfg, seed):
        t = time.time()
        P, ep, vl = c.fit_ann(Xa["train"], Y["train"], Xa["val"], Y["val"], Xa["test"], seed, a.epochs, bs=cfg["bs"], lr=cfg["lr"], width=cfg["width"], depth=cfg["depth"], dropout=cfg["dropout"], wd=cfg["wd"], patience=3)
        print(f"{cfg} seed {seed}: best epoch {ep}, val {vl:.4f}, {time.time() - t:.0f}s", flush=True)
        return P, ep, vl
    stage1 = []
    for cfg in cfgs:
        P, ep, vl = run(cfg, 0); stage1.append((vl, cfg, ep))
        pd.DataFrame([dict(**cf, val=v, best_epoch=e) for v, cf, e in stage1]).to_csv(f"{D}/tune_v5_stage1.csv", index=False)
    top = [cf for _, cf, _ in sorted(stage1, key=lambda r: r[0])[:3]]
    finals = []
    for cfg in top:
        runs = [run(cfg, s) for s in range(3)]
        finals.append((float(np.mean([r[2] for r in runs])), cfg, runs))
    best_val, best_cfg, runs = min(finals, key=lambda r: r[0])
    print("chosen ANN", best_cfg, "mean val", round(best_val, 4), flush=True)
    rows = []
    for s, (P, ep, vl) in enumerate(runs):
        for h, n in enumerate(c.HEADS):
            m = Y["test"][:, h] >= 0
            rows.append(dict(model="ann_tuned", head=n, seed=s, best_epoch=ep, val_log_loss=vl, **c.metrics(Y["test"][m, h], P[m, h])))
    for n in c.HEADS:
        rows.append(dict(model="logistic_tuned", head=n, **out["logistic"]["test"][n]))
    df = pd.DataFrame(rows); df.to_csv(f"{D}/tune_v5_test.csv", index=False)
    json.dump(dict(logistic_C=bestC, ann=best_cfg, stage2=[dict(cfg=cf, mean_val=v) for v, cf, _ in finals]), open(f"{D}/tune_v5_chosen.json", "w"), indent=1)
    cols = ["log_loss", "auc", "ece", "brier", "precision", "recall", "f1"]
    with pd.option_context("display.width", 200, "display.float_format", "{:.4f}".format):
        for n in c.HEADS[::-1]:
            print(f"\n== {n} test ==")
            print(df[df["head"] == n].groupby("model")[cols].mean().to_string())


if __name__ == "__main__":
    main()
