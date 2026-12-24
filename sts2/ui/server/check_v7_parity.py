"""Regression test for the UI engine: Engine.predict against scripts/compare_v1_v5.design plus the saved network, on real test rows.

  ../sts_cockpit_venv/bin/python -I ui/server/check_v7_parity.py [model id ...] [--n 1000]

For each model (default: every V7 model, one V6 set model, the production ensemble and the single model slot) it takes N rows of data/snapshots/test_all.csv.gz (compass rows after floor 18 and A10 act-3 rows are always included), builds the
UI state of each row, and requires the largest logit difference between the two paths to be below 1e-4. Rows whose bosses are unknown are skipped (training treats them as all zeros, the UI
averages over them). V8 / V9 models get the row's enchantments (from the sidecar tables, as the UI sends them) and the 300 rows with the most enchanted cards are always included. The production
ensemble is compared with the mean of its members' design + network probabilities.
"""
import os, sys, argparse
import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import engine as E
import compare_v1_v5 as c
import set_net


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="*")
    ap.add_argument("--n", type=int, default=1000)
    a = ap.parse_args()
    df = pd.read_csv(os.path.join(ROOT, "data", "snapshots", "test_all.csv.gz"), keep_default_na=False, dtype={"relics": str, "cards": str, "ups": str})
    for col in ["relics", "cards", "ups"]:
        df[col] = df[col].map(lambda x: tuple(x.split("|")) if x else ())
    df = df[df["character"].isin(c.CHARS)].reset_index(drop=True)
    act, asc = df["act"].values, df["ascension"].values
    ok = (df["boss1"] != "") & ((act < 2) | (df["boss2"] != "")) & ((act < 3) | (df["boss3"] != ""))
    ok &= (df["boss3b"] != "") == ((act >= 3) & (asc >= 10))
    df = df[ok].reset_index(drop=True)
    comp = c.has_compass(df)
    tab2 = c.ench_table2()
    nen = np.array([sum(1 for e in tab2.get(h, ()) if e[2] < f or (f == 1 and e[2] == 1)) for h, f in zip(df['run_hash'].values, df['floor'].values)])
    force = np.where(comp & (df["floor"].values > 18))[0]
    force = np.concatenate([force[:300], np.argsort(-nen)[:300], np.where((df["act"].values >= 3) & (df["ascension"].values >= 10) & ~comp)[0][:300]])
    rng = np.random.default_rng(0)
    take = np.unique(np.concatenate([force, rng.choice(len(df), min(a.n, len(df)), replace=False)]))[:max(a.n, len(force))]
    rows = df.iloc[take].reset_index(drop=True)
    print(f"{len(rows)} rows: {int(c.has_compass(rows).sum())} with the compass, {int(((rows['act'] >= 3) & (rows['ascension'] >= 10)).sum())} A10 act 3")
    ids = a.models or [m["id"] for m in E.list_all_runs() if "_V7_" in m["id"]] + ["set_V6_fliphard_d128L4attn_surv_s0_1126", "production", "production-single"]
    known = {m["id"]: m for m in E.list_models() + E.list_all_runs()}
    bad = 0
    for mid in ids:
        if mid not in known:
            print(mid, "not found")
            continue
        eng = E.EnsembleEngine(known[mid]["path"]) if known[mid]["kind"] == "ensemble" else E.Engine(known[mid]["path"])
        members = eng.members if known[mid]["kind"] == "ensemble" else [eng]
        ver = eng.cfg.get("features", "V6")
        states = []
        for _, r in rows.iterrows():
            f, ac = int(r["floor"]), int(r["act"])
            ends = (f, f + 16) if ac == 1 else (f - 1, f) if ac == 2 else (f - 2, f - 1)
            cards, ups = {}, {}
            for x in r["cards"]:
                cards[x] = cards.get(x, 0) + 1
            for x in r["ups"]:
                ups[x] = ups.get(x, 0) + 1
            ench = {}
            for card, kind, ff, am in tab2.get(r["run_hash"], ()):
                if ff < f or (f == 1 and ff == 1):
                    ench.setdefault(card, []).append([kind, am])
            states.append(dict(ench=ench, character=r["character"].replace("CHARACTER.", ""), floor=f, cards=cards, ups=ups, relics=list(r["relics"]), hp=int(r["hp"]), max_hp=int(r["max_hp"]), gold=int(r["gold"]),
                               ascension=int(r["ascension"]), ends=list(ends),
                               boss=dict(act1=r["boss1"], act2=r["boss2"], act3=r["boss3"], act3b=r["boss3b"])))
        for mem in members:
            mem.copy_caps = {}   # the server's copy clamp is a UI choice; the network's own caps (as in training) stay
        P = np.array(eng.predict(states, clamp=True))
        Rs = []
        for mem in members:
            mem.copy_caps = {}
            X = c.design(rows, mem.cfg.get("features", "V6"), dict(cards=mem.cards, relics=mem.relics), "ann").toarray().astype(np.float32)
            with torch.no_grad():
                x = torch.from_numpy(X)
                o = mem.net(x)
                if mem.surv:
                    o = set_net.milestone_logits(o, (x[:, len(E.CHARS)] * 50.0).round(), asc=(x[:, len(E.CHARS) + 1] * 10.0).round())
                Rs.append(torch.sigmoid(o).numpy())
        R = np.mean(Rs, 0)
        if getattr(eng, "cal", None) is not None:   # the Platt layer: Engine.predict(calibrated=True) against calibration.apply on the reference probabilities
            import calibration
            dc = np.abs(np.array(eng.predict(states, clamp=True, calibrated=True)) - calibration.apply(R, eng.cal)).max()
            print(f"   calibrated probabilities: max difference {dc:.1e} {'ok' if dc < 1e-5 else 'FAIL'}")
            bad += dc >= 1e-5
        lg = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))
        mid_ = (R > 1e-3) & (R < 1 - 1e-3)   # float32 sigmoids saturate near 0 and 1, where logits are rounding noise: compare probabilities everywhere and logits only away from the ends
        d = np.where(mid_, np.abs(lg(P) - lg(R)), 0.0)
        dp = np.abs(P - R).max()
        flag = "ok" if d.max() < 1e-4 and dp < 5e-7 else "FAIL"
        bad += flag == "FAIL"
        print(f"{mid} ({ver}{', survival' if eng.surv else ''}): max logit difference {d.max():.2e} (head {d.max(0).round(6).tolist()}), max probability difference {dp:.1e} {flag}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
