"""Logistic regression vs multi-head ANN on snapshot rows, four nested feature sets, trained on finetune, scored on test.

  ../sts_cockpit_venv/bin/python scripts/compare_v1_v4.py [--seeds 3] [--epochs 12] [--max-train-rows N]

  V1 character, floor, ascension
  V2 + relics held on arrival
  V3 + gold
  V4 + hp (hp fraction and max hp)

Heads: beat_act1_boss, beat_act2_boss, win (rows already past a milestone are left out of that head's loss / fit).
Logistic: one regression per head (floor and ascension one-hot, since neither is linear; the rest linear). ANN: one network, three outputs, floor and ascension as numbers.
Validation (ANN epoch choice) is the newest 10% of finetune runs by start_time; the logistic regression is fit on all finetune rows.
Reports log loss, AUC, ECE (10 equal-width bins), Brier, precision / recall / F1 at 0.5 per head, plus a constant base-rate reference.
"""
import argparse, json, os, time
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from torch import nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

D = "data"
HEADS = ["beat_act1_boss", "beat_act2_boss", "win"]
CHARS = ["CHARACTER." + c for c in ["IRONCLAD", "SILENT", "DEFECT", "REGENT", "NECROBINDER"]]
VERSIONS = {"V1": [], "V2": ["relics"], "V3": ["relics", "gold"], "V4": ["relics", "gold", "hp"]}
MIN_RELIC_ROWS = 50
MAX_FLOOR = 56
MAX_ASC = 10


def load():
    sp_ = pd.read_csv(f"{D}/splits/split.csv.gz", usecols=["run_hash", "start_time"])
    out = {}
    for s in ["finetune", "test"]:
        df = pd.read_csv(f"{D}/snapshots/{s}.csv.gz", keep_default_na=False, dtype={"relics": str}).merge(sp_, on="run_hash", how="left")
        df["relics"] = df["relics"].map(lambda x: tuple(x.split("|")) if x else ())
        out[s] = df[df["character"].isin(CHARS)].reset_index(drop=True)
    ft = out["finetune"]
    cut = ft.drop_duplicates("run_hash")["start_time"].quantile(0.9)
    out["train"], out["val"] = ft[ft["start_time"] <= cut].reset_index(drop=True), ft[ft["start_time"] > cut].reset_index(drop=True)
    return out


def relic_vocab(df):
    c = pd.Series([r for t in df["relics"] for r in t]).value_counts()
    return sorted(c[c >= MIN_RELIC_ROWS].index)


def relic_matrix(df, vocab):
    idx = {r: i for i, r in enumerate(vocab)}
    indptr, indices = [0], []
    for t in df["relics"]:
        indices += [idx[r] for r in t if r in idx]
        indptr.append(len(indices))
    return sp.csr_matrix((np.ones(len(indices), np.float32), indices, indptr), shape=(len(df), len(vocab)))


def design(df, version, vocab, kind):
    """kind 'logit': one-hot floor and ascension; kind 'ann': numeric floor and ascension. Returns a sparse matrix."""
    parts = [sp.csr_matrix(np.stack([(df["character"] == c).values for c in CHARS], 1).astype(np.float32))]
    fl, asc = df["floor"].clip(1, MAX_FLOOR).values, df["ascension"].clip(0, MAX_ASC).values
    if kind == "logit":
        parts.append(sp.csr_matrix((np.ones(len(df), np.float32), (np.arange(len(df)), fl - 1)), shape=(len(df), MAX_FLOOR)))
        parts.append(sp.csr_matrix((np.ones(len(df), np.float32), (np.arange(len(df)), asc)), shape=(len(df), MAX_ASC + 1)))
    else:
        parts.append(sp.csr_matrix(np.stack([fl / 50.0, asc / 10.0], 1).astype(np.float32)))
    f = VERSIONS[version]
    if "relics" in f:
        parts.append(relic_matrix(df, vocab))
    if "gold" in f:
        parts.append(sp.csr_matrix((df["gold"].clip(0, 3000).values / 500.0).astype(np.float32)[:, None]))
    if "hp" in f:
        hp_pct = (df["hp"].clip(lower=0) / df["max_hp"].clip(lower=1)).clip(0, 1).values
        parts.append(sp.csr_matrix(np.stack([hp_pct, df["max_hp"].clip(0, 200).values / 100.0], 1).astype(np.float32)))
    return sp.hstack(parts).tocsr()


def metrics(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    ll = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    brier = np.mean((p - y) ** 2)
    bins = np.minimum((p * 10).astype(int), 9)
    ece = sum(abs(p[bins == b].mean() - y[bins == b].mean()) * (bins == b).mean() for b in range(10) if (bins == b).any())
    pred = p >= 0.5
    tp = (pred & (y == 1)).sum()
    prec = tp / pred.sum() if pred.sum() else 0.0
    rec = tp / (y == 1).sum() if (y == 1).sum() else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    auc = roc_auc_score(y, p) if 0 < y.mean() < 1 else float("nan")
    return dict(n=len(y), base=y.mean(), log_loss=ll, auc=auc, ece=ece, brier=brier, precision=prec, recall=rec, f1=f1)


def fit_logistic(Xtr, Ytr, Xte):
    P = np.zeros((Xte.shape[0], len(HEADS)))
    for h in range(len(HEADS)):
        m = Ytr[:, h] >= 0
        clf = LogisticRegression(C=1.0, max_iter=300).fit(Xtr[m], Ytr[m, h])
        P[:, h] = clf.predict_proba(Xte)[:, 1]
    return P


class Net(nn.Module):
    def __init__(self, n_in, width=256, depth=4, dropout=0.1):
        super().__init__()
        layers, d = [], n_in
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.ReLU(), nn.Dropout(dropout)]
            d = width
        self.body, self.out = nn.Sequential(*layers), nn.Linear(d, len(HEADS))

    def forward(self, x):
        return self.out(self.body(x))


def masked_bce(logits, y):
    m = (y >= 0).float()
    l = nn.functional.binary_cross_entropy_with_logits(logits, y.clamp(min=0), reduction="none")
    return (l * m).sum() / m.sum().clamp(min=1)


def predict(net, X, bs=65536):
    net.eval()
    out = []
    with torch.no_grad():
        for i in range(0, X.shape[0], bs):
            out.append(torch.sigmoid(net(torch.from_numpy(X[i:i + bs].toarray()))).numpy())
    return np.concatenate(out)


def fit_ann(Xtr, Ytr, Xva, Yva, Xte, seed, epochs, bs=1024, lr=2e-3):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    net = Net(Xtr.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * int(np.ceil(Xtr.shape[0] / bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    Yt = torch.from_numpy(Ytr.astype(np.float32))
    best, best_state, best_ep = 9, None, -1
    for ep in range(epochs):
        net.train()
        order = rng.permutation(Xtr.shape[0])
        for i in range(0, len(order), bs):
            ix = order[i:i + bs]
            x = torch.from_numpy(Xtr[ix].toarray())
            loss = masked_bce(net(x), Yt[ix])
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        pv = predict(net, Xva)
        vl = np.mean([metrics(Yva[Yva[:, h] >= 0, h], pv[Yva[:, h] >= 0, h])["log_loss"] for h in range(len(HEADS))])
        if vl < best:
            best, best_ep, best_state = vl, ep, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    return predict(net, Xte), best_ep, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--max-train-rows", type=int, default=0)
    ap.add_argument("--versions", default="V1,V2,V3,V4")
    a = ap.parse_args()
    torch.set_num_threads(os.cpu_count() or 4)
    d = load()
    if a.max_train_rows:
        d["train"] = d["train"].sample(a.max_train_rows, random_state=0).reset_index(drop=True)
    vocab = relic_vocab(d["train"])
    print({k: len(v) for k, v in d.items()}, "relic vocab", len(vocab), flush=True)
    Y = {k: d[k][HEADS].values for k in ["train", "val", "test"]}
    rows = []

    def add(model, version, P, extra=None):
        for h, name in enumerate(HEADS):
            m = Y["test"][:, h] >= 0
            rows.append(dict(model=model, version=version, head=name, **metrics(Y["test"][m, h], P[m, h]), **(extra or {})))

    base = np.array([Y["train"][Y["train"][:, h] >= 0, h].mean() for h in range(len(HEADS))])
    add("base_rate", "-", np.tile(base, (len(d["test"]), 1)))
    for v in a.versions.split(","):
        t = time.time()
        Xl = {k: design(d[k], v, vocab, "logit") for k in ["train", "val", "test"]}
        Xl["train"] = sp.vstack([Xl["train"], Xl["val"]]).tocsr()
        Yl = np.vstack([Y["train"], Y["val"]])
        add("logistic", v, fit_logistic(Xl["train"], Yl, Xl["test"]), dict(n_features=Xl["train"].shape[1]))
        print(f"{v} logistic done {time.time() - t:.0f}s", flush=True)
        Xa = {k: design(d[k], v, vocab, "ann") for k in ["train", "val", "test"]}
        for s in range(a.seeds):
            P, ep, vl = fit_ann(Xa["train"], Y["train"], Xa["val"], Y["val"], Xa["test"], s, a.epochs)
            add("ann", v, P, dict(seed=s, best_epoch=ep, val_log_loss=vl, n_features=Xa["train"].shape[1]))
            print(f"{v} ann seed {s}: best epoch {ep}, val {vl:.4f}, {time.time() - t:.0f}s", flush=True)
        pd.DataFrame(rows).to_csv(f"{D}/compare_v1_v4_runs.csv", index=False)
    df = pd.DataFrame(rows)
    df.to_csv(f"{D}/compare_v1_v4_runs.csv", index=False)
    cols = ["log_loss", "auc", "ece", "brier", "precision", "recall", "f1"]
    g = df.groupby(["head", "model", "version"], sort=False)[cols].mean().reset_index()
    g.to_csv(f"{D}/compare_v1_v4.csv", index=False)
    with pd.option_context("display.width", 200, "display.float_format", "{:.4f}".format):
        for h in HEADS[::-1]:
            print(f"\n== {h} (test n={int(df[(df['head'] == h)]['n'].iloc[0])}, base rate {df[df['head'] == h]['base'].iloc[0]:.3f}) ==")
            print(g[g["head"] == h].drop(columns="head").to_string(index=False))


if __name__ == "__main__":
    main()
