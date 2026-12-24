"""Learning rate, schedule and network size sweep for the pretrain -> finetune ANN.

  ../sts_cockpit_venv/bin/python scripts/lr_size_sweep.py run
  ../sts_cockpit_venv/bin/python scripts/lr_size_sweep.py report

Screen (seed 0). Each pretrained model is finetuned at every ratio in RATIOS (finetune lr = ratio x pretrain lr), all selection on the finetune validation rows.
  prev      previous settings: width 512, depth 4, pretrain lr 5e-4, 8-epoch schedule stopped early (patience 2), finetune ratio 0.2, 10-epoch schedule stopped early (patience 3)
  new rows  3-epoch pretrain schedule and 4-epoch finetune schedule, both run to the end so the one-cycle rate has decayed; lr in {1e-4, 2.5e-4, 5e-4} for each of width 512 depth 4,
            1024 x 4 and 1024 x 6
The best cell by validation, and prev, are then rerun for seeds 1 and 2; test is scored for those two only (3-seed means).
"""
import json, os, sys, time
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_v1_v5 as c
import pretrain_finetune as pf

D = "data"
RATIOS = [0.05, 0.1, 0.2]
BASE = dict(width=512, depth=4, dropout=0.3, wd=0.01, bs=2048)
CELLS = [dict(name="prev", lr=5e-4, **BASE, pre_epochs=8, pre_pat=2, ft_epochs=10, ft_pat=3, ratios=[0.2])]
SIZES = {"w512d4": {}, "w1024d4": dict(width=1024), "w1024d6": dict(width=1024, depth=6)}
CELLS += [dict(name=f"{n}_lr{lr:g}", lr=lr, **dict(BASE, **o), pre_epochs=3, pre_pat=0, ft_epochs=4, ft_pat=0, ratios=RATIOS) for n, o in SIZES.items() for lr in (1e-4, 2.5e-4, 5e-4)]


def pipeline(cell, seed, Xp, Yp, X, Y):
    kw = {k: cell[k] for k in ("width", "depth", "dropout", "wd")}
    t = time.time()
    _, ep1, vl1, state = c.fit_ann(Xp, Yp, X["val"], Y["val"], X["test"], seed, cell["pre_epochs"], bs=cell["bs"], lr=cell["lr"], patience=cell["pre_pat"], return_state=True, **kw)
    out = []
    for r in cell["ratios"]:
        P, ep2, vl2 = c.fit_ann(X["train"], Y["train"], X["val"], Y["val"], X["test"], seed, cell["ft_epochs"], bs=cell["bs"], lr=cell["lr"] * r, patience=cell["ft_pat"], init=state, **kw)
        print(f"{cell['name']} ratio {r} seed {seed}: pretrain best epoch {ep1} val {vl1:.4f}; finetune best epoch {ep2} val {vl2:.4f}; {time.time() - t:.0f}s", flush=True)
        out.append(dict(name=cell["name"], ratio=r, seed=seed, pre_val=vl1, val=vl2, ep=(ep1, ep2), P=P))
    return out


def run():
    torch.set_num_threads(os.cpu_count() or 4)
    d = c.load(); vocab = json.load(open(pf.VOCAB))
    Xp, Yp = pf.stream(pf.PRE, vocab, "ann")
    X = {k: c.design(d[k], "V5", vocab, "ann") for k in ["train", "val", "test"]}
    Y = {k: d[k][c.HEADS].values for k in ["train", "val", "test"]}
    print("pretrain rows", Xp.shape, flush=True)
    screen = []
    for cell in CELLS:
        screen += pipeline(cell, 0, Xp, Yp, X, Y)
        pd.DataFrame([{k: v for k, v in r.items() if k != "P"} for r in screen]).assign(ep=lambda f: f["ep"].astype(str)).to_csv(f"{D}/lr_size_screen.csv", index=False)
    cells = {c_["name"]: c_ for c_ in CELLS}
    best = min((r for r in screen if r["name"] != "prev"), key=lambda r: r["val"])
    print("best new cell by validation:", best["name"], best["ratio"], f"val {best['val']:.4f}", flush=True)
    finals = {"prev": [r for r in screen if r["name"] == "prev"], "best": [best]}
    for label, cell, ratio in [("prev", cells["prev"], 0.2), ("best", dict(cells[best["name"]], ratios=[best["ratio"]]), best["ratio"])]:
        for s in (1, 2):
            finals[label] += pipeline(cell, s, Xp, Yp, X, Y)
    rows = []
    for label, rs in finals.items():
        for r in rs:
            rows += pf.metrics_rows(f"ann_{label}", Y["test"], r["P"], dict(seed=r["seed"], val_log_loss=r["val"], config=r["name"], ratio=r["ratio"]))
    pd.DataFrame(rows).to_csv(f"{D}/lr_size_final.csv", index=False)


def report():
    cols = ["log_loss", "auc", "ece", "brier", "precision", "recall", "f1"]
    s = pd.read_csv(f"{D}/lr_size_screen.csv")
    with pd.option_context("display.width", 200, "display.float_format", "{:.4f}".format):
        print("== screen (seed 0, validation, mean of the three heads' log loss) ==\n" + s.sort_values("val").to_string(index=False))
        if os.path.exists(f"{D}/lr_size_final.csv"):
            df = pd.read_csv(f"{D}/lr_size_final.csv")
            for n in c.HEADS[::-1]:
                print(f"\n== {n} test, 3-seed mean ==\n" + df[df["head"] == n].groupby("model")[cols].mean().to_string())


if __name__ == "__main__":
    {"run": run, "report": report}[sys.argv[1]]()
