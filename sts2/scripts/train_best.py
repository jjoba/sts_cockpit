"""Train and save the current best sts2 model, plus the additive logistic reference the benchmark compares it with.

  ../sts_cockpit_venv/bin/python scripts/train_best.py ann        # -> model_objects/ann_pf_w1024d4.pt
  ../sts_cockpit_venv/bin/python scripts/train_best.py logistic   # -> model_objects/logistic_ft_c0.1.npz

ann       1024 x 4, dropout 0.3, wd 0.01, batch 2048; pretrain on the older builds (lr 5e-4, 3-epoch schedule), finetune on v0.111.0+ at 0.2 x lr (4-epoch schedule); seed 0.
          Epochs are chosen on the finetune validation rows (the newest 10% of finetune runs). The file holds the weights and the settings needed to rebuild the inputs.
logistic  one regression per head (C = 0.1) on finetune train + validation runs, one-hot floor and ascension. Additive in cards and relics by construction.
Test log loss is printed so the saved model can be checked against lr_size_final.csv (win 0.3892 over 3 seeds).
"""
import json, os, sys
import numpy as np, pandas as pd, scipy.sparse as sp, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_v1_v5 as c
import pretrain_finetune as pf
from sklearn.linear_model import LogisticRegression

D = "data"
OUT = "model_objects"
CFG = dict(width=1024, depth=4, dropout=0.3, wd=0.01, bs=2048, lr=5e-4, pre_epochs=3, ft_epochs=4, ft_ratio=0.2)


def train_ann():
    torch.set_num_threads(os.cpu_count() or 4)
    d = c.load(); vocab = json.load(open(pf.VOCAB))
    Xp, Yp = pf.stream(pf.PRE, vocab, "ann")
    X = {k: c.design(d[k], "V5", vocab, "ann") for k in ["train", "val", "test"]}
    Y = {k: d[k][c.HEADS].values for k in ["train", "val", "test"]}
    kw = {k: CFG[k] for k in ("width", "depth", "dropout", "wd")}
    _, ep1, vl1, state = c.fit_ann(Xp, Yp, X["val"], Y["val"], X["test"], 0, CFG["pre_epochs"], bs=CFG["bs"], lr=CFG["lr"], return_state=True, **kw)
    P, ep2, vl2, state = c.fit_ann(X["train"], Y["train"], X["val"], Y["val"], X["test"], 0, CFG["ft_epochs"], bs=CFG["bs"], lr=CFG["lr"] * CFG["ft_ratio"], init=state, return_state=True, **kw)
    print(f"pretrain best epoch {ep1} val {vl1:.4f}; finetune best epoch {ep2} val {vl2:.4f}", flush=True)
    for r in pf.metrics_rows("ann", Y["test"], P):
        print(r["head"], f"log loss {r['log_loss']:.4f} auc {r['auc']:.4f} ece {r['ece']:.4f}")
    os.makedirs(OUT, exist_ok=True)
    torch.save(dict(state=state, config=CFG, n_in=X["train"].shape[1], vocab=vocab, heads=c.HEADS, chars=c.CHARS, val_log_loss=vl2), f"{OUT}/ann_pf_w1024d4.pt")


def train_logistic():
    d = c.load(); vocab = json.load(open(pf.VOCAB))
    X = {k: c.design(d[k], "V5", vocab, "logit") for k in ["train", "val", "test"]}
    Y = {k: d[k][c.HEADS].values for k in ["train", "val", "test"]}
    Xft, Yft = sp.vstack([X["train"], X["val"]]).tocsr(), np.vstack([Y["train"], Y["val"]])
    coef, icpt, P = [], [], np.zeros((X["test"].shape[0], 3))
    for h in range(3):
        m = Yft[:, h] >= 0
        clf = LogisticRegression(C=0.1, max_iter=500).fit(Xft[m], Yft[m, h])
        coef.append(clf.coef_[0]); icpt.append(clf.intercept_[0]); P[:, h] = clf.predict_proba(X["test"])[:, 1]
    for r in pf.metrics_rows("logistic", Y["test"], P):
        print(r["head"], f"log loss {r['log_loss']:.4f} auc {r['auc']:.4f} ece {r['ece']:.4f}")
    os.makedirs(OUT, exist_ok=True)
    np.savez(f"{OUT}/logistic_ft_c0.1.npz", coef=np.array(coef), intercept=np.array(icpt))


if __name__ == "__main__":
    {"ann": train_ann, "logistic": train_logistic}[sys.argv[1]]()
