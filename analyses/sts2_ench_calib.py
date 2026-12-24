"""Do runs that really hold an enchantment do as badly as the model says? Finished test runs (clean for 12.9.1 and 12.9.3), floor >= 2. For each enchant kind, sample runs whose
deck holds that kind at the state's floor, up to 3 states per run. Score each state as it is (pred_with) and with every copy of that kind removed (pred_without, raw). Compare with the
observed outcome. Also a control sample of states with no enchantments. Output rows to <out.csv.gz>.
usage: ench_calib.py <manifest> <out.csv.gz> [runs_per_kind]"""
import sys, collections, numpy as np, pandas as pd
sys.path[:0] = ["scripts", "ui/server"]
import engine_v12 as e

man, out = sys.argv[1], sys.argv[2]; NR = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
eng = e.EngineV12(man)
E = pd.read_csv("data/snapshots/enchant2.csv.gz", dtype=str)
byrun = {rh: [t.split("~") for t in s.split("|")] for rh, s in zip(E.run_hash, E.ench)}
sp = pd.read_csv("data/splits/split.csv.gz", usecols=["run_hash", "abandoned"]).set_index("run_hash")["abandoned"]
T = pd.read_csv("data/snapshots/test_all.csv.gz")
T = T[(T.floor >= 2) & (T.run_hash.map(sp).values == 0)].reset_index(drop=True)
rng = np.random.default_rng(11)


def state(r, drop=None):
    cards = collections.Counter([x for x in str(r.cards).split("|") if x]); ups = collections.Counter([x for x in str(r.ups).split("|") if x and x != "nan"])
    act = e.act_of(r.floor)
    boss = {f"act{k}": getattr(r, f"boss{k}") for k in range(1, act + 1) if isinstance(getattr(r, f"boss{k}"), str)}
    ench = collections.defaultdict(list); kinds = []
    for cid, k, fl, am in byrun.get(r.run_hash, []):
        if int(fl) <= r.floor and cid in cards and len(ench[cid]) < cards[cid]:
            kinds.append((k, cid.startswith(("STRIKE_", "DEFEND_"))))
            if k != drop:
                ench[cid].append([k, float(am)])
    s = dict(character=r.character.split(".")[1], dread=bool(int(getattr(r, "dread", 0) or 0)), floor=int(r.floor), ascension=int(r.ascension), cards=dict(cards), ups=dict(ups),
             relics=[x for x in str(r.relics).split("|") if x and x != "nan"], hp=int(r.hp), max_hp=int(r.max_hp), gold=int(r.gold), build=r.build_id, boss=boss,
             ench={k: v for k, v in ench.items() if v})
    return s, kinds


# which kinds each row holds (cheap pass without building states)
held = collections.defaultdict(list)   # kind -> row indices
none = []
for i, r in enumerate(T.itertuples()):
    lst = byrun.get(r.run_hash)
    if not lst:
        none.append(i); continue
    cards = set(str(r.cards).split("|")); ks = {k for cid, k, fl, am in lst if int(fl) <= r.floor and cid in cards}
    if not ks:
        none.append(i)
    for k in ks:
        held[k].append(i)
rows = []
def pick(idx):
    g = T.loc[idx]; runs = g.run_hash.unique(); runs = rng.choice(runs, min(NR, len(runs)), replace=False)
    g = g[g.run_hash.isin(runs)]
    ne = g.run_hash.value_counts(); g = g.sample(frac=1, random_state=1).groupby("run_hash").head(3)
    return g.assign(wt=g.run_hash.map(ne).values / g.run_hash.map(g.run_hash.value_counts()).values)   # inverse selection probability: every eligible state counts once
for k in sorted(held):
    if k not in e.c.ENCH_KINDS:
        continue
    g = pick(held[k]); S, M = [], []
    for r in g.itertuples():
        s1, kinds = state(r); s0, _ = state(r, drop=k)
        S += [s1, s0]; M.append((r, any(b for kk, b in kinds if kk == k)))
    P = np.array(eng.predict(S, calibrated=False))
    for j, (r, basic) in enumerate(M):
        rows.append(dict(kind=k, basic=basic, run_hash=r.run_hash, floor=r.floor, act=r.act, character=r.character, wt=r.wt, y1=r.beat_act1_boss, y2=r.beat_act2_boss, yw=r.win,
                         w1=P[2 * j, 0], w2=P[2 * j, 1], ww=P[2 * j, 2], o1=P[2 * j + 1, 0], o2=P[2 * j + 1, 1], ow=P[2 * j + 1, 2]))
    print(k, len(g), flush=True)
g = pick(none); S = [state(r)[0] for r in g.itertuples()]; P = np.array(eng.predict(S, calibrated=False))
for r, p in zip(g.itertuples(), P):
    rows.append(dict(kind="NONE", basic=False, run_hash=r.run_hash, floor=r.floor, act=r.act, character=r.character, wt=r.wt, y1=r.beat_act1_boss, y2=r.beat_act2_boss, yw=r.win,
                     w1=p[0], w2=p[1], ww=p[2], o1=p[0], o2=p[1], ow=p[2]))
pd.DataFrame(rows).to_csv(out, index=False, compression="gzip"); print("saved", out, len(rows))
