"""Pick decisions and boss info of the test runs, for scripts/interaction_bench.py.

  ../sts_cockpit_venv/bin/python -I scripts/extract_decisions.py [--splits test] [--workers 4]

Writes data/bench/<split>_{card_decisions,relic_decisions,run_info}.csv.gz.

card_decisions   one row per card reward (combat, elite, event and boss rewards that offer 3 cards; shops are not picks).
  The state is the one on arriving at floor f = reward floor + 1 (same convention as make_snapshots.py) with the picked card taken back out of the deck:
  character, ascension, floor, act, hp, max_hp, gold, relics, cards, ups (as in the snapshot files), then
  opt1..opt3  offered card ids ('' if absent), up1..up3 1 if that offer is already upgraded, pick = 0 for skip or 1..3 (a pick that is not one of the offers counts as skip),
  win / beat_act1_boss / beat_act2_boss labels as in the snapshots, boss1, boss2, boss3 (see run_info), run_hash.
relic_decisions  the Ancient's relic offer at the start of each act (3 relics, only points that gave exactly one relic): same state columns with the picked relic taken out of
  relics, opt1..opt3 offered relic ids, pick = 1..3, plus the labels and bosses.
run_info         one row per run: run_hash, character, ascension, win, n_acts, boss1, boss2, boss3 (the boss encounter ids rebuilt from the seed, known for every run of a v0.109.0+ solo
  standard run; for others the logged ones, '' if the run died before that act's boss fight), act1_end, act2_end (last floor of the acts).
"""
import argparse, csv, gzip, json, os, random, sys
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_snapshots as ms
from act_bosses import rebuilt_boss_labels

D = "data"
CHARS = {"CHARACTER." + c for c in ["IRONCLAD", "SILENT", "DEFECT", "REGENT", "NECROBINDER", "FOOL"]}
STATE = ["run_hash", "character", "ascension", "floor", "act", "hp", "max_hp", "gold", "relics", "cards", "ups"]
LABELS = ms.HEADS
CARD_FIELDS = STATE + ["opt1", "opt2", "opt3", "up1", "up2", "up3", "pick"] + LABELS + ["boss1", "boss2", "boss3"]
RELIC_FIELDS = STATE + ["opt1", "opt2", "opt3", "pick"] + LABELS + ["boss1", "boss2", "boss3"]
INFO_FIELDS = ["run_hash", "character", "ascension", "win", "n_acts", "boss1", "boss2", "boss3", "act1_end", "act2_end"]
REWARD_POINTS = {"monster", "elite", "unknown", "boss"}


def bosses(r):
    """the three act bosses: rebuilt from the seed (act_bosses.py, known for every run of a v0.109.0+ solo standard run, whether or not the boss was fought), else the logged ones"""
    b = list(rebuilt_boss_labels(r)[:3])
    return b if any(b) else logged_bosses(r)


def logged_bosses(r):
    out = []
    for a in r["map_point_history"][:3]:
        last = a[-1] if a else None
        m = last["rooms"][0].get("model_id", "") if last and last["map_point_type"] == "boss" and last["rooms"] else ""
        out.append(m.replace("ENCOUNTER.", ""))
    return out + [""] * (3 - len(out))


def remove_one(items, x):
    items = list(items)
    if x in items:
        items.remove(x)
    return items


def decisions(r):
    p = r["players"][0]
    acts = r["map_point_history"]
    lens = [len(a) for a in acts]
    total = sum(lens)
    stats = [pt["player_stats"][0] for a in acts for pt in a]
    types = [pt["map_point_type"] for a in acts for pt in a]
    if total == 0 or any("current_hp" not in s or "max_hp" not in s or "current_gold" not in s for s in stats):
        return [], [], None
    act_ends = [sum(lens[:i + 1]) for i in range(len(lens))]
    bs = bosses(r)
    ents, upgrades = ms.card_entries(r)
    relics = [(x["id"], x.get("floor_added_to_deck", 0)) for x in p["relics"]]
    reached2, reached3 = len(acts) >= 2 or r["win"], len(acts) >= 3 or r["win"]
    cards_out, relics_out = [], []

    for i, st in enumerate(stats):
        pt_floor = i + 1
        f = pt_floor + 1  # the state on arriving at the next floor, which is built from this point's end-of-point stats (as in make_snapshots.py)
        act = 1 + sum(pt_floor > e for e in act_ends[:2])
        hp, max_hp, gold = st["current_hp"], st["max_hp"], st["current_gold"]
        labels = [int(reached2) if act == 1 else -1, int(reached3) if act <= 2 else -1, int(bool(r["win"]))]
        cards, ups = ms.deck_at(ents, upgrades, f)
        held = sorted(i_ for i_, fl in relics if fl < f)
        head = [r["run_hash"], p["character"], r["ascension"], f, act, hp, max_hp, gold]
        if types[i] in REWARD_POINTS and st.get("card_choices") and len(st["card_choices"]) == 3:
            ch = st["card_choices"]
            ids = [c["card"]["id"].replace("CARD.", "") for c in ch]
            ups_off = [int(c["card"].get("current_upgrade_level", 0) > 0) for c in ch]
            picked = [k for k, c in enumerate(ch) if c["was_picked"]]
            pick = picked[0] + 1 if picked else 0
            base_cards, base_ups = list(cards), list(ups)
            if pick:
                base_cards = remove_one(cards, ids[pick - 1])
                if ups_off[pick - 1]:
                    base_ups = remove_one(ups, ids[pick - 1])
            if len(picked) <= 1 and (not pick or ids[pick - 1] in cards):
                cards_out.append(head + ["|".join(held), "|".join(base_cards), "|".join(base_ups)] + ids + ups_off + [pick] + labels + bs)
        if types[i] == "ancient" and st.get("ancient_choice") and len(st.get("relic_choices", [])) == 1:
            ch = st["ancient_choice"]
            if len(ch) == 3 and sum(bool(c.get("was_chosen")) for c in ch) == 1:
                ids = ["RELIC." + c["TextKey"] for c in ch]
                pick = [k for k, c in enumerate(ch) if c.get("was_chosen")][0] + 1
                got = st["relic_choices"][0]["choice"]
                if got == ids[pick - 1] and got in held:
                    relics_out.append(head + ["|".join(remove_one(held, got)), "|".join(cards), "|".join(ups)] + ids + [pick] + labels + bs)
    info = [r["run_hash"], p["character"], r["ascension"], int(bool(r["win"])), len(acts)] + bs + [act_ends[0] if act_ends else 0, act_ends[1] if len(act_ends) > 1 else 0]
    return cards_out, relics_out, info


def work(args):
    path, hashes, w, n_workers, part = args
    n = [0, 0, 0]
    with gzip.open(part + "_cards.gz", "wt", newline="") as fc, gzip.open(part + "_relics.gz", "wt", newline="") as fr, gzip.open(part + "_info.gz", "wt", newline="") as fi:
        wc, wr, wi = csv.writer(fc), csv.writer(fr), csv.writer(fi)
        for i, line in enumerate(gzip.open(path, "rt")):
            if i % n_workers != w:
                continue
            m = ms.HASH.search(line)
            if not m or m.group(1) not in hashes:
                continue
            r = json.loads(line)
            c_, r_, info = decisions(r)
            if info is None:
                continue
            wc.writerows(c_); wr.writerows(r_); wi.writerow(info)
            n[0] += len(c_); n[1] += len(r_); n[2] += 1
    print(f"{os.path.basename(path)} worker {w}: {n[0]} card, {n[1]} relic decisions, {n[2]} runs", flush=True)
    return part


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="test")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    sp = pd.read_csv(f"{D}/splits/split.csv.gz")
    os.makedirs(f"{D}/bench/_parts", exist_ok=True)
    for split in a.splits.split(","):
        s = sp[sp["split"] == split]
        jobs = []
        for src, g in s.groupby("source"):
            hashes = set(g["run_hash"])
            n_w = a.workers if os.path.getsize(ms.SOURCE_PATHS[src]) > 3e8 else 1
            jobs += [(ms.SOURCE_PATHS[src], hashes, w, n_w, f"{D}/bench/_parts/{split}_{len(jobs) + w:03d}") for w in range(n_w)]
        with ProcessPoolExecutor(a.workers) as ex:
            parts = list(ex.map(work, jobs))
        for kind, fields in [("cards", CARD_FIELDS), ("relics", RELIC_FIELDS), ("info", INFO_FIELDS)]:
            name = {"cards": "card_decisions", "relics": "relic_decisions", "info": "run_info"}[kind]
            with gzip.open(f"{D}/bench/{split}_{name}.csv.gz", "wt", newline="") as fo:
                csv.writer(fo).writerow(fields)
                for part in parts:
                    with gzip.open(f"{part}_{kind}.gz", "rt") as fi:
                        fo.write(fi.read())
                    os.remove(f"{part}_{kind}.gz")
            n = sum(1 for _ in gzip.open(f"{D}/bench/{split}_{name}.csv.gz", "rt")) - 1
            print(f"{split} {name}: {n} rows", flush=True)


if __name__ == "__main__":
    main()
