"""Retrain the best model for the "every state once" distribution and compare all floors with weighted sampling.

  ../sts_cockpit_venv/bin/python -I scripts/train_allfloors.py

Same network and rates as train_best.py (1024 x 4, dropout 0.3, wd 0.01, batch 2048, pretrain lr 5e-4, finetune lr 1e-4, seed 0). What changes:
  pretrain   the 4-floors-per-run rows of the older builds, each weighted max(run floors / 4, 1) (scaled to mean 1) so that every state counts as often as it would if all floors were used
  validation every floor of the validation runs (newest 10% of finetune runs), the epoch is chosen on that, so it matches the way the model is used
  finetune A the 4-floors-per-run rows, same weights                      -> model_objects/ann_pf_w1024d4_w4floors.pt
  finetune B every floor of every finetune training run, no weights       -> model_objects/ann_pf_w1024d4_allfloors.pt
The two finetunes start from the same pretrained weights, so B - A is what all floors add over weighted sampling. Finetune schedules are 3 epochs (B sees ~7x more rows per epoch).
"""
import json, os, sys, time
import numpy as np, pandas as pd, scipy.sparse as sp, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_v1_v5 as c
import pretrain_finetune as pf

D, OUT = "data", "model_objects"
CFG = dict(width=1024, depth=4, dropout=0.3, wd=0.01, bs=2048, lr=5e-4, pre_epochs=3, ft_epochs=3, ft_ratio=0.2)


def stream_runs(path, vocab, keep=None):
    Xs, Ys, runs = [], [], []
    for ch in pf.chunks(path):
        if keep is not None:
            ch = ch[ch["run_hash"].isin(keep)]
        if not len(ch):
            continue
        Xs.append(c.design(ch, "V5", vocab, "ann")); Ys.append(ch[c.HEADS].values.astype(np.int8)); runs.append(ch["run_hash"].values)
        print(f"  {sum(x.shape[0] for x in Xs)} rows", flush=True)
    return sp.vstack(Xs).tocsr(), np.vstack(Ys), np.concatenate(runs)


def main():
    torch.set_num_threads(os.cpu_count() or 4)
    d = c.load(); vocab = json.load(open(pf.VOCAB))
    L = pd.read_csv(f"{D}/splits/split.csv.gz", usecols=["run_hash", "floors"]).set_index("run_hash")["floors"]
    train_runs, val_runs = set(d["train"]["run_hash"]), set(d["val"]["run_hash"])
    wt = lambda runs: np.maximum(pd.Series(runs).map(L).values / 4.0, 1.0)
    print("pretrain rows", flush=True)
    Xp, Yp, rp = stream_runs(pf.PRE, vocab)
    wp = wt(rp); wp = (wp / wp.mean()).astype(np.float32); print("pretrain weights: min %.2f max %.2f" % (wp.min(), wp.max()), flush=True)
    print("finetune all-floor rows", flush=True)
    Xa, Ya, ra = stream_runs(f"{D}/snapshots/finetune_all.csv.gz", vocab, train_runs | val_runs)
    is_val = pd.Series(ra).isin(val_runs).values
    Xva, Yva = Xa[is_val], Ya[is_val]
    Xtr_all, Ytr_all = Xa[~is_val], Ya[~is_val]
    del Xa
    print("all-floor train rows", Xtr_all.shape, "val rows", Xva.shape, flush=True)
    X4, Y4 = c.design(d["train"], "V5", vocab, "ann"), d["train"][c.HEADS].values
    w4 = wt(d["train"]["run_hash"].values); w4 = (w4 / w4.mean()).astype(np.float32)
    Xte = c.design(d["test"], "V5", vocab, "ann")
    kw = {k: CFG[k] for k in ("width", "depth", "dropout", "wd")}

    def save(state, name, val, extra):
        torch.save(dict(state=state, config=dict(CFG, **extra), n_in=Xte.shape[1], vocab=vocab, heads=c.HEADS, chars=c.CHARS, val_log_loss=val), f"{OUT}/{name}.pt")

    t = time.time()
    _, ep1, vl1, state0 = c.fit_ann(Xp, Yp, Xva, Yva, Xte, 0, CFG["pre_epochs"], bs=CFG["bs"], lr=CFG["lr"], weights=wp, return_state=True, **kw)
    print(f"pretrain (weighted): best epoch {ep1} every-state val {vl1:.4f}  {time.time() - t:.0f}s", flush=True)
    del Xp
    save(state0, "ann_pf_w1024d4_weighted_pretrain_only", vl1, dict(finetune="none", pretrain_weighted=True))
    t = time.time()
    _, ep, vl, s = c.fit_ann(X4, Y4, Xva, Yva, Xte, 0, CFG["ft_epochs"], bs=CFG["bs"], lr=CFG["lr"] * CFG["ft_ratio"], weights=w4, init=state0, return_state=True, **kw)
    print(f"finetune A (4 floors, weighted): best epoch {ep} every-state val {vl:.4f}  {time.time() - t:.0f}s", flush=True)
    save(s, "ann_pf_w1024d4_w4floors", vl, dict(finetune="4 floors weighted L/4", pretrain_weighted=True))
    t = time.time()
    _, ep, vl, s = c.fit_ann(Xtr_all, Ytr_all, Xva, Yva, Xte, 0, CFG["ft_epochs"], bs=CFG["bs"], lr=CFG["lr"] * CFG["ft_ratio"], init=state0, return_state=True, **kw)
    print(f"finetune B (all floors): best epoch {ep} every-state val {vl:.4f}  {time.time() - t:.0f}s", flush=True)
    save(s, "ann_pf_w1024d4_allfloors", vl, dict(finetune="all floors", pretrain_weighted=True))


if __name__ == "__main__":
    main()
