"""Enchantment sanity check: on real validation states (no ensemble trained on them), enchant one plain copy of each deck card with each enchantment kind seen on that card in the data,
and record the change in predicted probability (points, raw, all three heads) against the same state unenchanted. Existing enchantments of the state (sidecar, applied by that floor) are kept.
usage: ench_sanity.py <manifest> <out.csv.gz> [runs_per_char]"""
import sys, json, os, collections, numpy as np, pandas as pd
sys.path[:0] = ["scripts", "ui/server"]
import engine_v12 as e

man, out = sys.argv[1], sys.argv[2]; NPC = int(sys.argv[3]) if len(sys.argv) > 3 else 150
eng = e.EngineV12(man); V = set(eng.cards)
cat = json.load(open("ui/server/data/catalog.json")); CARD = {c["id"]: c for c in cat["cards"]}
# enchantments seen per card (sidecar: card~kind~floor~amount)
E = pd.read_csv("data/snapshots/enchant2.csv.gz", dtype=str)
seen = collections.Counter(); amt = collections.defaultdict(list); byrun = {}
for rh, s in zip(E.run_hash, E.ench):
    lst = [t.split("~") for t in s.split("|")]; byrun[rh] = lst
    for cid, k, fl, am in lst:
        seen[(cid, k)] += 1; amt[k].append(float(am))
AMT = {k: float(np.median(v)) for k, v in amt.items()}
PAIRS = collections.defaultdict(list)
for (cid, k), n in seen.items():
    if n >= 20 and k in e.c.ENCH_KINDS:
        PAIRS[cid].append(k)
rng = np.random.default_rng(7)
val = pd.read_csv("data/snapshots/val.csv.gz")
val = val[val.floor >= 2]
rows = []
for ch, g in val.groupby("character"):
    runs = rng.choice(g.run_hash.unique(), min(NPC, g.run_hash.nunique()), replace=False)
    pick = g[g.run_hash.isin(runs)].groupby("run_hash").sample(1, random_state=7)
    for r in pick.itertuples():
        cards = collections.Counter([x for x in str(r.cards).split("|") if x]); ups = collections.Counter([x for x in str(r.ups).split("|") if x and x != "nan"])
        act = e.act_of(r.floor)
        boss = {f"act{k}": getattr(r, f"boss{k}") for k in range(1, act + 1) if isinstance(getattr(r, f"boss{k}"), str)}
        ench = collections.defaultdict(list)
        for cid, k, fl, am in byrun.get(r.run_hash, []):
            if int(fl) <= r.floor and cid in cards:
                ench[cid].append([k, float(am)])
        base = dict(character=ch.split(".")[1], dread=bool(int(getattr(r, "dread", 0) or 0)), floor=int(r.floor), ascension=int(r.ascension), cards=dict(cards), ups=dict(ups), relics=[x for x in str(r.relics).split("|") if x and x != "nan"],
                    hp=int(r.hp), max_hp=int(r.max_hp), gold=int(r.gold), build=r.build_id, boss=boss, ench={k: v for k, v in ench.items()})
        S, meta = [base], []
        for cid, n in cards.items():
            free = n - ups.get(cid, 0) - len(ench.get(cid, []))
            if free <= 0 or cid not in V:
                continue
            for k in PAIRS.get(cid, []):
                s2 = dict(base, ench={**base["ench"], cid: base["ench"].get(cid, []) + [[k, AMT.get(k, 1.0)]]}); S.append(s2)
                meta.append((cid, k, n))
        if not meta:
            continue
        P = np.array(eng.predict(S, calibrated=False)) * 100
        for (cid, k, n), p in zip(meta, P[1:]):
            d = p - P[0]; ci = CARD.get(cid, {})
            rows.append(dict(character=ch, run_hash=r.run_hash, floor=int(r.floor), act=act, ascension=int(r.ascension), build=r.build_id, deck=sum(cards.values()), card=cid, copies=n,
                             type=ci.get("type"), rar=ci.get("rar"), cost=ci.get("cost"), kind=k, base_win=P[0, 2], d_act1=d[0], d_act2=d[1], d_win=d[2]))
    print(ch, len(rows), flush=True)
pd.DataFrame(rows).to_csv(out, index=False, compression="gzip"); print("saved", out, len(rows))
