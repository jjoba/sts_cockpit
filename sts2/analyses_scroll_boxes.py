import gzip, json, sys, collections
import numpy as np, pandas as pd
sys.path.insert(0, "ui/server")
from engine import Engine
S = "RELIC.SCROLL_BOXES"
df = pd.read_csv("data/snapshots/test_all.csv.gz")
df = df[df.relics.fillna("").str.contains("SCROLL_BOXES") & (df.floor.between(2, 8))]
hashes = set(df.run_hash)
print("rows", len(df), "runs", len(hashes))
packs = {}
for line in gzip.open("data/raw/runs-v0.111.0.jsonl.gz", "rt"):
    if '"SCROLL_BOXES"' not in line: continue
    r = json.loads(line)
    if r["run_hash"] in hashes and r["map_point_history"] and r["map_point_history"][0]:
        g = r["map_point_history"][0][0]["player_stats"][0].get("cards_gained", [])
        if len(g) == 3: packs[r["run_hash"]] = [c["id"].replace("CARD.", "") for c in g]
df = df[df.run_hash.isin(packs)]
print("with 3 card pack", len(df), df.run_hash.nunique())
def cnt(s): return dict(collections.Counter(s.split("|"))) if isinstance(s, str) else {}
def state(row, drop_cards, drop_relic):
    cards, ups = cnt(row.cards), cnt(row.ups)
    if drop_cards:
        for c in packs[row.run_hash]:
            if cards.get(c, 0) > 0:
                cards[c] -= 1
                if ups.get(c, 0) > cards[c]: ups[c] = cards[c]
    rel = [x for x in (row.relics.split("|") if isinstance(row.relics, str) else []) if not (drop_relic and x == S)]
    return dict(character=row.character.replace("CHARACTER.", ""), ascension=int(row.ascension), floor=int(row.floor), hp=row.hp, max_hp=row.max_hp, gold=row.gold,
                cards={k: v for k, v in cards.items() if v}, ups={k: v for k, v in ups.items() if v}, relics=rel,
                boss=dict(act1=row.boss1, act2=row.boss2, act3=row.boss3, act3b=row.boss3b) if isinstance(row.boss1, str) else None)
e = Engine()
rows = list(df.itertuples())
out = {}
for name, dc, dr in [("full", 0, 0), ("relic_no_cards", 1, 0), ("cards_no_relic", 0, 1), ("neither", 1, 1)]:
    out[name] = np.array(e.predict([state(r, dc, dr) for r in rows]))
y = df[["beat_act1_boss", "beat_act2_boss", "win"]].values
heads = ["act1_boss", "act2_boss", "win"]
print("observed mean", y.clip(0).mean(0).round(4))
for k, v in out.items(): print(f"{k:16s} mean pred", v.mean(0).round(4))
def eff(a, b): return (out[a] - out[b]).mean(0).round(4)
print("pack cards effect (full - relic_no_cards)  ", eff("full", "relic_no_cards"))
print("relic token alone (relic_no_cards - neither)", eff("relic_no_cards", "neither"))
print("relic token given cards (full - cards_no_relic)", eff("full", "cards_no_relic"))
print("cards without relic (cards_no_relic - neither)", eff("cards_no_relic", "neither"))
# per-run clustering for interval of relic-alone effect
d = pd.DataFrame({"h": df.run_hash.values, **{f"a{i}": (out["relic_no_cards"] - out["neither"])[:, i] for i in range(3)}, **{f"c{i}": (out["full"] - out["relic_no_cards"])[:, i] for i in range(3)}}).groupby("h").mean()
for pre, nm in [("a", "relic alone"), ("c", "pack cards")]:
    for i, h in enumerate(heads):
        x = d[f"{pre}{i}"].values; print(f"{nm} {h}: {x.mean():+.4f} +- {1.96 * x.std() / np.sqrt(len(x)):.4f}")
