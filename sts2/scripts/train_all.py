"""All-floors training of the boss-aware model (V6) and its matching boss-free control (V5). All floors is the default finetune and evaluation set from here on.

  ../sts_cockpit_venv/bin/python -I scripts/train_all.py [--jobs V6:0,V6:1,V5:1]

One job = a feature set and a seed, same recipe as train_allfloors.py (tuned there):
  pretrain   the older builds' 4-floors-per-run rows weighted max(floors / 4, 1) (equal in expectation to all floors, which would be ~40M rows), 3-epoch one-cycle schedule, lr 5e-4
  finetune   EVERY floor of every finetune training run, unweighted, 1 epoch, lr 0.06 x 5e-4
  selection  epochs chosen on every floor of the validation runs (newest 10% of finetune runs)
  network    1024 x 4, dropout 0.3, wd 0.01, batch 2048
V6 = V5 + the 12 act-boss one-hot columns (compare_v1_v5.boss_block); the boss columns are all zeros for builds the seed rebuild cannot cover (before v0.109.0), so pretraining
mostly teaches everything except the boss input and finetuning (v0.111.0+, all rebuildable) teaches that. V5 is the same pipeline without those columns, so V6 vs V5 at the same
seed is the effect of the boss input; V5 seed 0 -> V5 seed 1 shows the seed noise. Saves model_objects/ann_<V>_allfloors_s<seed>.pt.
"""
import argparse, json, os, sys, time
import numpy as np, pandas as pd, scipy.sparse as sp, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_v1_v5 as c
import pretrain_finetune as pf
import controls

D, OUT = "data", "model_objects"
CFG = dict(width=1024, depth=4, dropout=0.3, wd=0.01, bs=2048, lr=5e-4, pre_epochs=3, ft_epochs=1, ft_ratio=0.06)


def stream_runs(path, vocab, keep=None):
    Xs, Ys, runs = [], [], []
    for ch in pf.chunks(path):
        if keep is not None:
            ch = ch[ch["run_hash"].isin(keep)]
        if not len(ch):
            continue
        Xs.append(c.design(ch, "V6", vocab, "ann")); Ys.append(ch[c.HEADS].values.astype(np.int8)); runs.append(ch["run_hash"].values)
        print(f"  {sum(x.shape[0] for x in Xs)} rows", flush=True)
    return sp.vstack(Xs).tocsr(), np.vstack(Ys), np.concatenate(runs)


VARIANTS = {"base": (False, False), "flip": (True, False), "cap": (False, True), "flipcap": (True, True),
            "hard": (False, "hard"), "fliphard": (True, "hard")}   # (upgrade flip penalty, copy caps: True = data-support caps, "hard" = the short list of cards that cannot stack), see controls.py


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--jobs", default="V6:0,V6:1,V5:1")
    ap.add_argument("--save-as", default="", help="file name (without .pt, under model_objects/) for a single job, instead of ann_<V>_allfloors_s<seed>[_variant]")
    a = ap.parse_args()
    jobs = [(j.split(":")[0], int(j.split(":")[1]), (j.split(":") + ["base"])[2]) for j in a.jobs.split(",")]
    if a.save_as and len(jobs) != 1:
        raise SystemExit("--save-as needs exactly one job")
    torch.set_num_threads(os.cpu_count() or 4)
    d = c.load(); vocab = json.load(open(pf.VOCAB))
    L = pd.read_csv(f"{D}/splits/split.csv.gz", usecols=["run_hash", "floors"]).set_index("run_hash")["floors"]
    train_runs, val_runs = set(d["train"]["run_hash"]), set(d["val"]["run_hash"])
    print("pretrain rows", flush=True)
    Xp, Yp, rp = stream_runs(pf.PRE, vocab)
    wp = np.maximum(pd.Series(rp).map(L).values / 4.0, 1.0); wp = (wp / wp.mean()).astype(np.float32)
    print("finetune all-floor rows", flush=True)
    Xa, Ya, ra = stream_runs(f"{D}/snapshots/finetune_all.csv.gz", vocab, train_runs | val_runs)
    is_val = pd.Series(ra).isin(val_runs).values
    Xva, Yva, Xtr, Ytr = Xa[is_val], Ya[is_val], Xa[~is_val], Ya[~is_val]
    del Xa
    Xte = c.design(d["test"].head(20000), "V6", vocab, "ann")
    n5 = Xp.shape[1] - c.N_BOSS_COLS
    print("pretrain", Xp.shape, "finetune train", Xtr.shape, "val", Xva.shape, flush=True)
    kw = {k: CFG[k] for k in ("width", "depth", "dropout", "wd")}
    for ver, seed, variant in jobs:
        flip, capped = VARIANTS[variant]
        caps = (controls.load_caps(vocab, controls.HARD_CAPS, default=[99, 99]) if capped == "hard" else controls.load_caps(vocab)) if capped else None
        penalty = controls.UpgradePenalty(vocab) if flip else None
        tag = f"{ver} seed {seed} {variant}"
        cut = (lambda X: X) if ver == "V6" else (lambda X: X[:, :n5])
        t = time.time()
        _, ep1, vl1, state0 = c.fit_ann(cut(Xp), Yp, cut(Xva), Yva, cut(Xte), seed, CFG["pre_epochs"], bs=CFG["bs"], lr=CFG["lr"], weights=wp, return_state=True, caps=caps, penalty=penalty, **kw)
        print(f"{tag} pretrain: best epoch {ep1} every-state val {vl1:.4f}  {time.time() - t:.0f}s", flush=True)
        t = time.time()
        _, ep, vl, s = c.fit_ann(cut(Xtr), Ytr, cut(Xva), Yva, cut(Xte), seed, CFG["ft_epochs"], bs=CFG["bs"], lr=CFG["lr"] * CFG["ft_ratio"], init=state0, return_state=True, caps=caps, penalty=penalty, **kw)
        print(f"{tag} finetune (all floors): every-state val {vl:.4f}  {time.time() - t:.0f}s", flush=True)
        os.makedirs(os.path.dirname(f"{OUT}/{a.save_as or 'x'}") or OUT, exist_ok=True)
        torch.save(dict(state=s, config=dict(CFG, features=ver, seed=seed, variant=variant), n_in=n5 + (c.N_BOSS_COLS if ver == "V6" else 0), vocab=vocab, heads=c.HEADS, chars=c.CHARS,
                        val_log_loss=vl, caps=caps),
                   (f"{OUT}/{a.save_as}" if a.save_as else f"{OUT}/ann_{ver}_allfloors_s{seed}" + ("" if variant == "base" else f"_{variant}")) + ".pt")


if __name__ == "__main__":
    main()
