"""Higher finetune ratios and recency weighting of the pretrain builds, on the best setting of lr_size_sweep.py.

  ../sts_cockpit_venv/bin/python scripts/recency_ratio.py run
  ../sts_cockpit_venv/bin/python scripts/recency_ratio.py report

Fixed: width 1024, depth 4, dropout 0.3, wd 0.01, batch 2048, pretrain lr 5e-4 (3-epoch schedule), finetune 4-epoch schedule.
Screen (seed 0, selection on the finetune validation rows): pretrain weighting in {none, half life 10 builds, half life 4 builds} x finetune ratio in {0.2, 0.3, 0.5, 1.0}.
  weight of a pretrain row = 0.5 ** ((newest pretrain build rank - its build rank) / half life), scaled to mean 1; build rank = position in version order (v0.110.1 newest)
The best cell is rerun for seeds 1 and 2 and scored on test next to the 3-seed 'ann_best' of lr_size_final.csv (no weighting, ratio 0.2, same settings).
"""
import json, os, re, sys, time
import numpy as np, pandas as pd, scipy.sparse as sp, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_v1_v5 as c
import pretrain_finetune as pf

D = "data"
CELL = dict(width=1024, depth=4, dropout=0.3, wd=0.01, bs=2048, lr=5e-4)
RATIOS = [0.2, 0.3, 0.5, 1.0]
HALF_LIVES = [None, 10, 4]


def stream_with_runs(vocab):
    Xs, Ys, runs = [], [], []
    for ch in pf.chunks(pf.PRE):
        Xs.append(c.design(ch, "V5", vocab, "ann")); Ys.append(ch[c.HEADS].values.astype(np.int8)); runs.append(ch["run_hash"].values)
        print(f"  {sum(x.shape[0] for x in Xs)} rows", flush=True)
    return sp.vstack(Xs).tocsr(), np.vstack(Ys), np.concatenate(runs)


def recency_weights(runs, half_life):
    if half_life is None:
        return None
    s = pd.read_csv(f"{D}/splits/split.csv.gz", usecols=["run_hash", "build_id", "split"])
    s = s[s["split"] == "pretrain"].drop_duplicates("run_hash").set_index("run_hash")["build_id"]
    key = lambda b: tuple(int(x) for x in re.match(r"v(\d+)\.(\d+)\.(\d+)", b).groups())
    order = {b: i for i, b in enumerate(sorted(s.unique(), key=key))}
    rank = pd.Series(runs).map(s).map(order).values.astype(float)
    w = 0.5 ** ((rank.max() - rank) / half_life)
    return (w / w.mean()).astype(np.float32)


def pipeline(hl, ratios, seed, Xp, Yp, wp, X, Y):
    kw = {k: CELL[k] for k in ("width", "depth", "dropout", "wd")}
    t = time.time()
    _, ep1, vl1, state = c.fit_ann(Xp, Yp, X["val"], Y["val"], X["test"], seed, 3, bs=CELL["bs"], lr=CELL["lr"], weights=wp, return_state=True, **kw)
    out = []
    for r in ratios:
        P, ep2, vl2 = c.fit_ann(X["train"], Y["train"], X["val"], Y["val"], X["test"], seed, 4, bs=CELL["bs"], lr=CELL["lr"] * r, init=state, **kw)
        print(f"half life {hl} ratio {r} seed {seed}: pretrain best epoch {ep1} val {vl1:.4f}; finetune best epoch {ep2} val {vl2:.4f}; {time.time() - t:.0f}s", flush=True)
        out.append(dict(half_life=str(hl), ratio=r, seed=seed, pre_val=vl1, val=vl2, ep=str((ep1, ep2)), P=P))
    return out


def run():
    torch.set_num_threads(os.cpu_count() or 4)
    d = c.load(); vocab = json.load(open(pf.VOCAB))
    Xp, Yp, runs = stream_with_runs(vocab)
    X = {k: c.design(d[k], "V5", vocab, "ann") for k in ["train", "val", "test"]}
    Y = {k: d[k][c.HEADS].values for k in ["train", "val", "test"]}
    W = {hl: recency_weights(runs, hl) for hl in HALF_LIVES}
    for hl, w in W.items():
        if w is not None:
            print(f"half life {hl}: weight min {w.min():.3f} max {w.max():.2f}", flush=True)
    screen = []
    for hl in HALF_LIVES:
        screen += pipeline(hl, RATIOS, 0, Xp, Yp, W[hl], X, Y)
        pd.DataFrame([{k: v for k, v in r.items() if k != "P"} for r in screen]).to_csv(f"{D}/recency_ratio_screen.csv", index=False)
    best = min(screen, key=lambda r: r["val"])
    print("best cell by validation:", best["half_life"], best["ratio"], f"val {best['val']:.4f}", flush=True)
    hl = None if best["half_life"] == "None" else int(best["half_life"])
    finals = [best] + [r for s in (1, 2) for r in pipeline(hl, [best["ratio"]], s, Xp, Yp, W[hl], X, Y)]
    rows = []
    for r in finals:
        rows += pf.metrics_rows("ann_recency_ratio_best", Y["test"], r["P"], dict(seed=r["seed"], val_log_loss=r["val"], half_life=r["half_life"], ratio=r["ratio"]))
    pd.DataFrame(rows).to_csv(f"{D}/recency_ratio_final.csv", index=False)


def report():
    cols = ["log_loss", "auc", "ece", "brier", "precision", "recall", "f1"]
    s = pd.read_csv(f"{D}/recency_ratio_screen.csv")
    with pd.option_context("display.width", 200, "display.float_format", "{:.4f}".format):
        print("== screen (seed 0, validation, mean of the three heads' log loss) ==\n" + s.sort_values("val").to_string(index=False))
        if os.path.exists(f"{D}/recency_ratio_final.csv"):
            df = pd.concat([pd.read_csv(f"{D}/recency_ratio_final.csv"), pd.read_csv(f"{D}/lr_size_final.csv").query("model == 'ann_best'").assign(model="ann_prev_best_unweighted_0.2")])
            for n in c.HEADS[::-1]:
                print(f"\n== {n} test, 3-seed mean ==\n" + df[df["head"] == n].groupby("model")[cols].mean().to_string())


if __name__ == "__main__":
    {"run": run, "report": report}[sys.argv[1]]()
