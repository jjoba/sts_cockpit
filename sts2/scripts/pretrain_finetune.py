"""Pretrain on the older builds, finetune on v0.111.0+, and the controls. All V5 inputs (cards, relics, gold, hp, character, floor, ascension), 4 sampled floors per run.

  ../sts_cockpit_venv/bin/python scripts/pretrain_finetune.py vocab      # card / relic vocabularies from pretrain + finetune train rows (ids in >= 50 rows)
  ../sts_cockpit_venv/bin/python scripts/pretrain_finetune.py ann        # scratch ANN, pretrain only, pretrain + finetune
  ../sts_cockpit_venv/bin/python scripts/pretrain_finetune.py logistic   # finetune only, pooled pretrain + finetune
  ../sts_cockpit_venv/bin/python scripts/pretrain_finetune.py report

ANN: the architecture settings of ANN_CONFIGS are each pretrained (early stopping on the finetune validation rows, the newest 10% of finetune runs), then finetuned at 0.2 x the
pretrain learning rate (early stopping on the same rows). The setting with the best validation log loss after finetuning is run for 3 seeds and scored on test.
The scratch ANN (tuned setting A trained on finetune train only) uses the same vocabulary, so the only difference to the finetuned one is the pretraining.
Logistic: fit on finetune train + validation runs (finetune only) or on pretrain + finetune train + validation runs (pooled); C for the pooled fit chosen on validation.
"""
import json, os, sys, time
from collections import Counter
import numpy as np, pandas as pd, scipy.sparse as sp, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_v1_v5 as c
from sklearn.linear_model import LogisticRegression

D = "data"
PRE = f"{D}/snapshots/pretrain.csv.gz"
VOCAB = f"{D}/pretrain_vocab.json"
ANN_CONFIGS = [dict(width=128, depth=2, dropout=0.5, wd=0.05, lr=3e-4, bs=512),      # A: tuned on finetune alone
               dict(width=256, depth=3, dropout=0.3, wd=0.01, lr=1e-3, bs=1024),
               dict(width=512, depth=3, dropout=0.3, wd=0.01, lr=1e-3, bs=2048),
               dict(width=512, depth=4, dropout=0.3, wd=0.01, lr=5e-4, bs=2048)]
TYPES = {"relics": str, "cards": str, "ups": str}


def chunks(path, size=250_000):
    for ch in pd.read_csv(path, chunksize=size, keep_default_na=False, dtype=TYPES):
        ch = ch[ch["character"].isin(c.CHARS)].reset_index(drop=True)
        for col in ["relics", "cards", "ups"]:
            ch[col] = ch[col].map(lambda x: tuple(x.split("|")) if x else ())
        yield ch


def build_vocab():
    d = c.load()
    cnt = {k: Counter() for k in ["relics", "cards"]}
    for k in cnt:
        cnt[k].update(r for t in d["train"][k] for r in set(t))
    n = 0
    for ch in chunks(PRE):
        n += len(ch)
        for k in cnt:
            cnt[k].update(r for t in ch[k] for r in set(t))
        print(f"  counted {n} pretrain rows", flush=True)
    # mod content (ids like CARD.MODNAME-X, RELIC.MODNAME-X, a '-' after the mod's name; vanilla ids never have one) is left out: it changes the game's balance, is rare (about 1% of runs)
    # and shows up as the worst upgrade and copy effects because the model has almost no data for it
    vocab = {k: sorted(i for i, v in cnt[k].items() if v >= c.MIN_VOCAB_ROWS and "-" not in i) for k in cnt}
    json.dump(vocab, open(VOCAB, "w"))
    print({k: len(v) for k, v in vocab.items()}, "(finetune-only vocab was 530 cards, 293 relics)")


def stream(path, vocab, kind):
    Xs, Ys = [], []
    for ch in chunks(path):
        Xs.append(c.design(ch, "V5", vocab, kind)); Ys.append(ch[c.HEADS].values.astype(np.int8))
        print(f"  {sum(x.shape[0] for x in Xs)} rows", flush=True)
    return sp.vstack(Xs).tocsr(), np.vstack(Ys)


def metrics_rows(model, Y, P, extra=None):
    out = []
    for h, n in enumerate(c.HEADS):
        m = Y[:, h] >= 0
        out.append(dict(model=model, head=n, **c.metrics(Y[m, h], P[m, h]), **(extra or {})))
    return out


def run_ann():
    torch.set_num_threads(os.cpu_count() or 4)
    d = c.load(); vocab = json.load(open(VOCAB))
    Xp, Yp = stream(PRE, vocab, "ann")
    X = {k: c.design(d[k], "V5", vocab, "ann") for k in ["train", "val", "test"]}
    Y = {k: d[k][c.HEADS].values for k in ["train", "val", "test"]}
    print("pretrain rows", Xp.shape, flush=True)
    rows, out = [], f"{D}/pretrain_finetune_ann.csv"

    def save():
        pd.DataFrame(rows).to_csv(out, index=False)

    A = ANN_CONFIGS[0]
    for s in range(3):  # scratch control, same vocabulary
        P, ep, vl = c.fit_ann(X["train"], Y["train"], X["val"], Y["val"], X["test"], s, 15, bs=A["bs"], lr=A["lr"], width=A["width"], depth=A["depth"], dropout=A["dropout"], wd=A["wd"], patience=3)
        print(f"scratch seed {s}: val {vl:.4f}", flush=True)
        rows += metrics_rows("ann_scratch", Y["test"], P, dict(seed=s, val_log_loss=vl, config=str(A))); save()

    def pipeline(cfg, seed):
        t = time.time()
        kw = dict(width=cfg["width"], depth=cfg["depth"], dropout=cfg["dropout"], wd=cfg["wd"])
        Ppre, ep1, vl1, state = c.fit_ann(Xp, Yp, X["val"], Y["val"], X["test"], seed, 8, bs=cfg["bs"], lr=cfg["lr"], patience=2, return_state=True, **kw)
        Pft, ep2, vl2 = c.fit_ann(X["train"], Y["train"], X["val"], Y["val"], X["test"], seed, 10, bs=cfg["bs"], lr=cfg["lr"] * 0.2, patience=3, init=state, **kw)
        print(f"{cfg} seed {seed}: pretrain best epoch {ep1} val {vl1:.4f}; finetune best epoch {ep2} val {vl2:.4f}; {time.time() - t:.0f}s", flush=True)
        return dict(Ppre=Ppre, Pft=Pft, ep=(ep1, ep2), val=(vl1, vl2))

    screen = []
    for cfg in ANN_CONFIGS:
        r = pipeline(cfg, 0); screen.append((r["val"][1], cfg, r))
    best_val, best, r0 = min(screen, key=lambda t: t[0])
    print("chosen on validation after finetuning:", best, flush=True)
    runs = [r0] + [pipeline(best, s) for s in (1, 2)]
    for s, r in enumerate(runs):
        rows += metrics_rows("ann_pretrain_only", Y["test"], r["Ppre"], dict(seed=s, val_log_loss=r["val"][0], config=str(best)))
        rows += metrics_rows("ann_pretrain_finetune", Y["test"], r["Pft"], dict(seed=s, val_log_loss=r["val"][1], config=str(best), best_epochs=str(r["ep"])))
    json.dump([dict(val_after_finetune=v, cfg=cf, pretrain_val=r["val"][0]) for v, cf, r in screen], open(f"{D}/pretrain_finetune_screen.json", "w"), indent=1)
    save()


def fit_logit(X, Y, Xte, C, sw=None):
    P = np.zeros((Xte.shape[0], 3))
    for h in range(3):
        m = Y[:, h] >= 0
        P[:, h] = LogisticRegression(C=C, max_iter=500).fit(X[m], Y[m, h]).predict_proba(Xte)[:, 1]
    return P


def run_logistic():
    d = c.load(); vocab = json.load(open(VOCAB))
    Xp, Yp = stream(PRE, vocab, "logit")
    X = {k: c.design(d[k], "V5", vocab, "logit") for k in ["train", "val", "test"]}
    Y = {k: d[k][c.HEADS].values for k in ["train", "val", "test"]}
    print("pretrain rows", Xp.shape, flush=True)
    Xft, Yft = sp.vstack([X["train"], X["val"]]).tocsr(), np.vstack([Y["train"], Y["val"]])
    rows = []
    rows += metrics_rows("logistic_finetune_only", Y["test"], fit_logit(Xft, Yft, X["test"], 0.1)); print("finetune-only done", flush=True)
    pd.DataFrame(rows).to_csv(f"{D}/pretrain_finetune_logistic.csv", index=False)
    Xpool_tr, Ypool_tr = sp.vstack([Xp, X["train"]]).tocsr(), np.vstack([Yp, Y["train"]])
    best = None
    for C in [0.1, 0.3, 1.0]:
        P = fit_logit(Xpool_tr, Ypool_tr, X["val"], C)
        vl = float(np.mean([c.metrics(Y["val"][Y["val"][:, h] >= 0, h], P[Y["val"][:, h] >= 0, h])["log_loss"] for h in range(3)]))
        print(f"pooled C={C}: val {vl:.4f}", flush=True)
        if best is None or vl < best[0]:
            best = (vl, C)
    Xall, Yall = sp.vstack([Xp, Xft]).tocsr(), np.vstack([Yp, Yft])
    rows += metrics_rows("logistic_pooled", Y["test"], fit_logit(Xall, Yall, X["test"], best[1]), dict(C=best[1]))
    pd.DataFrame(rows).to_csv(f"{D}/pretrain_finetune_logistic.csv", index=False)


def report():
    cols = ["log_loss", "auc", "ece", "brier", "precision", "recall", "f1"]
    old = pd.read_csv(f"{D}/tune_v5_test.csv").replace({"ann_tuned": "ann_finetune_only_old_vocab", "logistic_tuned": "logistic_finetune_only_old_vocab"})
    df = pd.concat([old] + [pd.read_csv(f"{D}/pretrain_finetune_{k}.csv") for k in ["ann", "logistic"] if os.path.exists(f"{D}/pretrain_finetune_{k}.csv")])
    order = ["logistic_finetune_only_old_vocab", "logistic_finetune_only", "logistic_pooled", "ann_finetune_only_old_vocab", "ann_scratch", "ann_pretrain_only", "ann_pretrain_finetune"]
    with pd.option_context("display.width", 200, "display.float_format", "{:.4f}".format):
        for n in c.HEADS[::-1]:
            g = df[df["head"] == n].groupby("model")[cols].mean()
            print(f"\n== {n} test ==\n" + g.reindex([o for o in order if o in g.index]).to_string())


if __name__ == "__main__":
    {"vocab": build_vocab, "ann": run_ann, "logistic": run_logistic, "report": report}[sys.argv[1]]()
