"""Snapshot rows (one row per sampled floor of a run) for the runs listed in data/splits/split.csv.gz.

  python -I scripts/make_snapshots.py [--splits finetune,test] [--floors-per-run 4] [--workers 6]  ->  data/snapshots/<split>.csv.gz

A row is the state on ARRIVING at floor f (floor 1 is the first map point, the Ancient room; floors count on across acts):
  relics   relics with floor_added_to_deck < f (the Ancient's pick, made on floor 1, is held from floor 2)
  hp, max_hp, gold   end of map point f - 1 (the logged values are end-of-point); floor 1 uses the start of run values rebuilt from map point 1's flows
  cards    the deck on arrival, rebuilt from the final deck plus the cards removed or transformed away (cards_removed, cards_transformed), as the ids that held it
           (floor_added_to_deck < f <= floor removed; a card added on floor 1 is held from floor 1, so the floor 1 deck includes any card the Ancient gave)
  ups      one id per upgrade event before f (upgraded_cards, and cards gained already upgraded), capped at the copies held. Checked on 271 runs: the events reproduce the final deck's upgrade levels exactly in 93% of runs (1,839 events vs 1,832 levels)
  character, ascension, floor, dread (1 = a Dread mode run, 0 = standard; make_split.py keeps both modes since 2026-12-23)
  boss1, boss2, boss3, boss3b   the act bosses rebuilt from the seed (act_bosses.py, no ENCOUNTER. prefix), for every row of the run whether or not the boss was fought; boss3b is the A10+
           second act 3 boss. '' when the run cannot be rebuilt (builds before v0.109.0, modded, co-op, old seeds): treat as unknown, not as a boss
Labels (heads), 1 = the run went on to the milestone, 0 = it did not, -1 = no answer to learn from (the row is already past it):
  beat_act1_boss   the run reached act 2 (or won)
  beat_act2_boss   the run reached act 3 (or won)
  win              the run won
Abandoned runs: censored by default (split.csv column censored = 1, set by make_split.py --abandon-loss-floor): a milestone they reached is 1, every one they did not reach is -1, win is -1.
The ones make_split.py marks censored = 0 are losses: every milestone they did not reach is 0.
Floors are sampled uniformly from 1..floors played, seeded by run_hash, so the rows are reproducible.
"""
import argparse, csv, glob, gzip, json, os, random, re, shutil, sys
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # python -I does not add the script's folder
from act_bosses import rebuilt_boss_labels
import boss_mask
from sources import source_paths

D = "data"
HASH = re.compile(r'"run_hash":\s*"([0-9a-f]+)"')
SOURCE_PATHS = source_paths()   # name -> path, see sources.py
HEADS = ["beat_act1_boss", "beat_act2_boss", "win"]
BOSS_FIELDS = ["boss1", "boss2", "boss3", "boss3b"]
MASK_BOSSES = True   # decision of 2026-12-06: a boss is '' (unknown) where boss_mask.json says the rebuild is not trusted for this build and ascension (same table as the UI); --no-mask-bosses restores the old behaviour


def start_state(stat):
    max_hp = stat["max_hp"] - stat.get("max_hp_gained", 0) + stat.get("max_hp_lost", 0)
    gold = stat["current_gold"] - stat.get("gold_gained", 0) + stat.get("gold_lost", 0) + stat.get("gold_spent", 0) + stat.get("gold_stolen", 0)
    return max_hp, max_hp, gold  # full health at the start


def card_entries(r):
    """(id, floor added, floor removed) for every card the run ever held; removed = inf for cards still in the final deck."""
    inf = 10 ** 6
    ents = [(c["id"], c.get("floor_added_to_deck", 1), inf) for c in r["players"][0]["deck"]]
    floor = 0
    upgrades = []  # (floor, id)
    for act in r["map_point_history"]:
        for pt in act:
            floor += 1
            st = pt["player_stats"][0]
            ents += [(c["id"], c.get("floor_added_to_deck", 1), floor) for c in st.get("cards_removed", [])]
            ents += [(t["original_card"]["id"], t["original_card"].get("floor_added_to_deck", 1), floor) for t in st.get("cards_transformed", [])]
            upgrades += [(floor, i) for i in st.get("upgraded_cards", [])]
            upgrades += [(floor, c["id"]) for c in st.get("cards_gained", []) for _ in range(c.get("current_upgrade_level", 0))]  # gained already upgraded
    return ents, upgrades


def deck_at(ents, upgrades, f):
    cards = [i for i, a, rm in ents if (a < f or (f == 1 and a == 1)) and f <= rm]
    ups = [i for u, i in upgrades if u < f]
    have = {}
    for i in cards:
        have[i] = have.get(i, 0) + 1
    kept, seen = [], {}
    for i in ups:  # cap at copies held
        seen[i] = seen.get(i, 0) + 1
        if seen[i] <= have.get(i, 0):
            kept.append(i)
    return sorted(c.replace("CARD.", "") for c in cards), sorted(c.replace("CARD.", "") for c in kept)


def snapshots(r, k, rng, censored=False):
    p = r["players"][0]
    acts = r["map_point_history"]
    lens = [len(a) for a in acts]
    total = sum(lens)
    if total == 0:
        return []
    stats = [pt["player_stats"][0] for a in acts for pt in a]
    if any("current_hp" not in s or "max_hp" not in s or "current_gold" not in s for s in stats):
        return []
    act_ends = [sum(lens[:i + 1]) for i in range(len(lens))]  # last floor of each act
    reached_act2 = len(acts) >= 2 or r["win"]
    reached_act3 = len(acts) >= 3 or r["win"]
    relics = [(x["id"], x.get("floor_added_to_deck", 0)) for x in p["relics"]]
    ents, upgrades = card_entries(r)
    floors = list(range(1, total + 1))
    if len(floors) > k:
        floors = sorted(rng.sample(floors, k))
    bl = dict(zip(BOSS_FIELDS, rebuilt_boss_labels(r)))
    if MASK_BOSSES:
        for act, fld in ((1, "boss1"), (2, "boss2"), (3, "boss3")):
            if bl[fld] and boss_mask.masked(r["build_id"], r["ascension"], act):
                bl[fld] = ""
        if bl["boss3b"] and boss_mask.masked(r["build_id"], r["ascension"], 3):
            bl["boss3b"] = ""
    out = []
    for f in floors:
        if f == 1:
            max_hp, hp, gold = start_state(stats[0])
        else:
            s = stats[f - 2]
            max_hp, hp, gold = s["max_hp"], s["current_hp"], s["current_gold"]
        cards, ups = deck_at(ents, upgrades, f)
        act = 1 + sum(f > e for e in act_ends[:2])  # 1, 2, or 3 (anything beyond act 2's end is act 3 or later)
        labels = [int(reached_act2) if act == 1 else -1, int(reached_act3) if act <= 2 else -1, int(bool(r["win"]))]
        if censored:  # an unfinished run: only the milestones it reached are known (a win is never an abandon)
            labels = [x if x == 1 else -1 for x in labels]
        out.append(dict(run_hash=r["run_hash"], build_id=r["build_id"], character=p["character"], ascension=r["ascension"], floor=f, act=act,
                        hp=hp, max_hp=max_hp, gold=gold, relics=tuple(sorted(i for i, fl in relics if fl < f)),
                        cards=cards, ups=ups,
                        **dict(zip(HEADS, labels)), **bl, dread=int(r.get("game_mode") == "dread")))
    return out


FIELDS = ["run_hash", "build_id", "character", "ascension", "floor", "act", "hp", "max_hp", "gold", "relics", "cards", "ups"] + HEADS + BOSS_FIELDS + ["dread"]   # dread: 1 = Dread mode run (2026-12-23, V13 input)


def work(args):
    # streams its rows to a part file (the lists as ids joined by |), so memory does not grow with the number of rows
    path, hashes, cens, w, n_workers, k, part = args
    n = wins = 0
    with gzip.open(part, "wt", newline="") as fh:
        wr = csv.writer(fh)
        for i, line in enumerate(gzip.open(path, "rt")):
            if i % n_workers != w:
                continue
            m = HASH.search(line)
            if not m or m.group(1) not in hashes:
                continue
            r = json.loads(line)
            for row in snapshots(r, k, random.Random(int(m.group(1), 16)), m.group(1) in cens):
                wr.writerow([("|".join(row[c]) if c in ("relics", "cards", "ups") else row[c]) for c in FIELDS])
                n += 1; wins += row["win"] == 1
    print(f"{os.path.basename(path)} worker {w}: {n} rows", flush=True)
    return part, n, wins


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="finetune,test")
    ap.add_argument("--floors-per-run", type=int, default=4, help="floors sampled per run; a number above the longest run (e.g. 999) keeps every floor")
    ap.add_argument("--suffix", default="", help="added to the output name, e.g. _all gives data/snapshots/finetune_all.csv.gz")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--no-mask-bosses", action="store_true", help="keep every rebuilt boss, whatever its build x ascension accuracy (the pre-V12 behaviour)")
    a = ap.parse_args()
    global MASK_BOSSES
    MASK_BOSSES = not a.no_mask_bosses
    sp = pd.read_csv(f"{D}/splits/split.csv.gz")
    os.makedirs(f"{D}/snapshots/_parts", exist_ok=True)
    for split in a.splits.split(","):
        s = sp[sp["split"] == split]
        jobs = []
        for src, g in s.groupby("source"):
            if src not in SOURCE_PATHS:
                raise SystemExit(f"{split}: runs from {src}, which this script does not read yet")
            hashes = set(g["run_hash"])
            cens = set(g.loc[g["censored"] == 1, "run_hash"]) if "censored" in g else set()
            n_w = a.workers if os.path.getsize(SOURCE_PATHS[src]) > 3e8 else 1  # every worker decompresses its whole file, so small files get one
            jobs += [(SOURCE_PATHS[src], hashes, cens, w, n_w, a.floors_per_run, f"{D}/snapshots/_parts/{split}{a.suffix}_{len(jobs) + w:03d}.csv.gz") for w in range(n_w)]
        jobs.sort(key=lambda j: -os.path.getsize(j[0]))
        with ProcessPoolExecutor(a.workers) as ex:
            parts = list(ex.map(work, jobs))
        out = f"{D}/snapshots/{split}{a.suffix}.csv.gz"
        with open(out, "wb") as fo:  # concatenated gzip members read as one file
            with gzip.open(fo, "wt", newline="") as fh:
                csv.writer(fh).writerow(FIELDS)
            for part, _, _ in parts:
                with open(part, "rb") as fi:
                    shutil.copyfileobj(fi, fo)
                os.remove(part)
        n, wins = sum(p[1] for p in parts), sum(p[2] for p in parts)
        print(f"{split}{a.suffix}: {s['run_hash'].nunique()} runs -> {n} rows, win rate {wins / n:.3f}", flush=True)


if __name__ == "__main__":
    main()
