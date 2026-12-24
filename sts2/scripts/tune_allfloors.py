"""Finetune rate for the all-floors arm of train_allfloors.py (it was worse than the pretrained weights at ratio 0.2: best epoch 0, val 0.5571 vs 0.5460 and 0.5373 for weighted 4 floors).

  ../sts_cockpit_venv/bin/python -I scripts/tune_allfloors.py

Starts from model_objects/ann_pf_w1024d4_weighted_pretrain_only.pt, finetunes on every floor of the finetune training runs for 1 epoch (one-cycle schedule over that epoch) at
ratio x 5e-4 for ratio in RATIOS, scored on every floor of the validation runs. The best is saved as model_objects/ann_pf_w1024d4_allfloors_tuned.pt.
"""
import json, os, sys, time
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_v1_v5 as c
import pretrain_finetune as pf
from train_allfloors import stream_runs, CFG, D, OUT

RATIOS = [0.2, 0.06, 0.02, 0.006]


def main():
    torch.set_num_threads(os.cpu_count() or 4)
    d = c.load(); vocab = json.load(open(pf.VOCAB))
    train_runs, val_runs = set(d["train"]["run_hash"]), set(d["val"]["run_hash"])
    Xa, Ya, ra = stream_runs(f"{D}/snapshots/finetune_all.csv.gz", vocab, train_runs | val_runs)
    is_val = pd.Series(ra).isin(val_runs).values
    Xva, Yva, Xtr, Ytr = Xa[is_val], Ya[is_val], Xa[~is_val], Ya[~is_val]
    Xte = c.design(d["test"], "V5", vocab, "ann")
    ck = torch.load(f"{OUT}/ann_pf_w1024d4_weighted_pretrain_only.pt", map_location="cpu", weights_only=False)
    kw = {k: CFG[k] for k in ("width", "depth", "dropout", "wd")}
    best = None
    for r in RATIOS:
        t = time.time()
        _, ep, vl, s = c.fit_ann(Xtr, Ytr, Xva, Yva, Xte, 0, 1, bs=CFG["bs"], lr=CFG["lr"] * r, init=ck["state"], return_state=True, **kw)
        print(f"all floors, ratio {r}, 1 epoch: every-state val {vl:.4f}  {time.time() - t:.0f}s", flush=True)
        if best is None or vl < best[0]:
            best = (vl, r, s)
    torch.save(dict(ck, state=best[2], val_log_loss=best[0], config=dict(CFG, finetune=f"all floors, ratio {best[1]}, 1 epoch", ft_ratio=best[1], ft_epochs=1)), f"{OUT}/ann_pf_w1024d4_allfloors_tuned.pt")
    print("best ratio", best[1], best[0])


if __name__ == "__main__":
    main()
