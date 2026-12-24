"""MLP with the V7 inputs (V6 + second act-3 boss + canonical floor), same recipe as train_all.py (pretrain 3 epochs weighted max(L/4, 1) on older builds' 4-floor rows, finetune 1 epoch at 0.06 x lr on every
floor, epoch chosen on every-state validation, flip penalty + hard copy caps = variant fliphard), but the feature version, width and depth are arguments. train_all.py itself is untouched (pipeline fingerprint).

  ../sts_cockpit_venv/bin/python -I scripts/train_mlp.py --save-as runs/mlp_V7_fliphard_w1024_s0 [--features V7] [--width 1024 --depth 4] [--seed 0]
"""
import argparse, json, os, sys, time
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_v1_v5 as c
import pretrain_finetune as pf
import controls
import train_all as ta
from train_set import stream_rows

D, OUT = "data", "model_objects"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--save-as", required=True, help="path under model_objects/ without .pt")
    ap.add_argument("--features", default="V7", choices=["V6", "V7"])
    ap.add_argument("--width", type=int, default=ta.CFG["width"]); ap.add_argument("--depth", type=int, default=ta.CFG["depth"]); ap.add_argument("--dropout", type=float, default=ta.CFG["dropout"])
    ap.add_argument("--variant", default="fliphard", choices=list(ta.VARIANTS)); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.set_num_threads(os.cpu_count() or 4)
    d = c.load(); vocab = json.load(open(pf.VOCAB))
    L = pd.read_csv(f"{D}/splits/split.csv.gz", usecols=["run_hash", "floors"]).set_index("run_hash")["floors"]
    train_runs, val_runs = set(d["train"]["run_hash"]), set(d["val"]["run_hash"])
    print("pretrain rows", flush=True)
    Xp, Yp, rp, _ = stream_rows(pf.PRE, vocab, a.features)
    wp = np.maximum(pd.Series(rp).map(L).values / 4.0, 1.0); wp = (wp / wp.mean()).astype(np.float32)
    print("finetune all-floor rows", flush=True)
    Xa, Ya, ra, _ = stream_rows(f"{D}/snapshots/finetune_all.csv.gz", vocab, a.features, train_runs | val_runs)
    is_val = pd.Series(ra).isin(val_runs).values
    Xva, Yva, Xtr, Ytr = Xa[is_val], Ya[is_val], Xa[~is_val], Ya[~is_val]
    del Xa
    Xte = c.design(d["test"].head(20000), a.features, vocab, "ann")
    print("pretrain", Xp.shape, "finetune train", Xtr.shape, "val", Xva.shape, flush=True)
    kw = dict(width=a.width, depth=a.depth, dropout=a.dropout, wd=ta.CFG["wd"])
    flip, capped = ta.VARIANTS[a.variant]
    caps = (controls.load_caps(vocab, controls.HARD_CAPS, default=[99, 99]) if capped == "hard" else controls.load_caps(vocab)) if capped else None
    penalty = controls.UpgradePenalty(vocab) if flip else None
    cfg = ta.CFG; tag = f"MLP {a.features} {a.width}x{a.depth} seed {a.seed} {a.variant}"
    t = time.time()
    _, ep1, vl1, state0 = c.fit_ann(Xp, Yp, Xva, Yva, Xte, a.seed, cfg["pre_epochs"], bs=cfg["bs"], lr=cfg["lr"], weights=wp, return_state=True, caps=caps, penalty=penalty, **kw)
    print(f"{tag} pretrain: best epoch {ep1} every-state val {vl1:.4f}  {time.time() - t:.0f}s", flush=True)
    t = time.time()
    _, ep, vl, s = c.fit_ann(Xtr, Ytr, Xva, Yva, Xte, a.seed, cfg["ft_epochs"], bs=cfg["bs"], lr=cfg["lr"] * cfg["ft_ratio"], init=state0, return_state=True, caps=caps, penalty=penalty, **kw)
    print(f"{tag} finetune (all floors): every-state val {vl:.4f}  {time.time() - t:.0f}s", flush=True)
    path = f"{OUT}/{a.save_as}.pt"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(dict(state=s, config=dict(cfg, width=a.width, depth=a.depth, dropout=a.dropout, features=a.features, seed=a.seed, variant=a.variant), n_in=Xp.shape[1], vocab=vocab, heads=c.HEADS, chars=c.CHARS,
                    val_log_loss=vl, caps=caps), path)
    print("saved", path, flush=True)


if __name__ == "__main__":
    main()
