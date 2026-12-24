"""Does it matter at which floor a card or Ancient relic offer is scored?

The decision files (extract_decisions.py) hold the state ON ARRIVING at floor f = reward floor + 1 with the picked item taken back out, i.e. exactly what the snapshots hold: an item gained on floor N is held
from floor N + 1. The cockpit UI used to score an offer at the floor you stand on (N) with the item already added, a state that no training row has. This script scores the same real decisions both ways and
compares how often the model's ranking of the three offers agrees with the player's pick:

  next   floor f (data convention: what the model was trained on)             -> UI after the change
  same   floor f - 1, act of that floor (what the UI did before the change)

Ranking = the UI's blend (0.75 x log P(nearest boss) + 0.25 x log P(win), act 3: win only) and the win head alone.

  ../sts_cockpit_venv/bin/python -I scripts/floor_offset_check.py [--n 20000] [--models production/current,runs/set_V6_fliphard_wide_s0_1126]
"""
import argparse, os, sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import interaction_bench as ib

ACT_END = (17, 34)
act_of = lambda f: 1 + (np.asarray(f) > ACT_END[0]).astype(int) + (np.asarray(f) > ACT_END[1]).astype(int)
sig = lambda z: 1 / (1 + np.exp(-z))


def scores(model, dec, kind, shift):
    d = dec.copy()
    d["floor"] = d["floor"] - shift
    d["act"] = act_of(d["floor"].values)
    slots = [1, 2, 3]
    Z = np.stack([model.logits(ib.option_states(d, kind, s)) for s in slots], 1)   # n, 3 slots, 3 heads
    P = sig(Z)
    near = np.where(d["act"].values[:, None] == 1, P[:, :, 0], np.where(d["act"].values[:, None] == 2, P[:, :, 1], P[:, :, 2]))
    blend = 0.75 * np.log(np.clip(near, 1e-9, 1)) + 0.25 * np.log(np.clip(P[:, :, 2], 1e-9, 1))
    return blend, np.log(np.clip(P[:, :, 2], 1e-9, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--models", default="production/current,runs/set_V6_fliphard_wide_s0_1126")
    a = ap.parse_args()
    ms = ib.load_models(a.models.split(","))
    info = pd.read_csv(f"{ib.B}/test_run_info.csv.gz", keep_default_na=False)
    bosses = ib.main_bosses(info)
    rows = []
    for kind in ("card", "relic"):
        dec = ib.load_decisions(kind, bosses, ms[0].vocab)
        if kind == "card":
            dec = dec[dec["pick"] > 0]                       # among the picks (skip excluded): the three offers are ranked
        dec = dec.sample(min(a.n, len(dec)), random_state=0).reset_index(drop=True)
        slot = (dec["pick"].values - 1)
        n = len(dec)
        first = dec["floor"].isin([2, 19, 36]).values if kind == "relic" else (dec["floor"].isin([18, 35])).values
        for m in ms:
            for shift, name in ((0, "next (data)"), (1, "same (old UI)")):
                blend, win = scores(m, dec, kind, shift)
                for rname, S in (("blend", blend), ("win", win)):
                    top = S.argmax(1)
                    rank = 1 + (S > S[np.arange(n), slot][:, None]).sum(1)
                    rows.append(dict(kind=kind, model=m.name, scored_at=name, ranking=rname, decisions=n, top1=(top == slot).mean(), mean_rank=rank.mean(),
                                     top1_act_start=(top == slot)[first].mean() if first.any() else np.nan, act_start_n=int(first.sum())))
    out = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print(out.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    os.makedirs(f"{ib.B}/floor_offset", exist_ok=True)
    out.to_csv(f"{ib.B}/floor_offset/floor_offset_check.csv", index=False)


if __name__ == "__main__":
    main()
