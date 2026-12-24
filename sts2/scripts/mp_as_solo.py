"""Multiplayer as spoofed single-player data (user, 2026-12-08: "use the multiplayer data as pretrain ... exactly the same features as finetune, spoof it as single player").

  ../sts_cockpit_venv/bin/python -I scripts/mp_as_solo.py [--max-records N]   ->  data/snapshots/mp_pretrain.csv.gz (8 floors per run, same columns as train.csv.gz), data/mp/mp_runs.csv.gz, data/mp/mp_summary.json

Every co-op SESSION (deduped by (seed, start_time // 60); each player uploads the same record) becomes one solo-shaped run PER PLAYER: that player's own final deck, relics, character, and own hp / gold flows
(player_stats matched by index, checked against player_id), with the TEAM's outcome (win, abandoned, how far the team got) as the label. Features are exactly the solo ones (V12 build era included); nothing about
the party enters. Bosses are all-zero 'unknown' (co-op is always masked, outstanding_experiments.md). Floors: a co-op act has one map point fewer than a solo act (16/15/14 against 17/16/15), so ONE dummy
point is inserted before the first boss point of every act that has a boss, which puts the act ends on the solo floors 17 / 33 / 48 (49 at A10 with the second boss) and keeps the survival head's hard-coded
milestones valid; the dummy carries the previous point's hp / gold / max hp and no flows, and every floor_added_to_deck / floor of a removal is remapped to the new numbering. Runs are filtered like the solo split
(standard, unmodded, released builds, the six characters, no mod ids, act lengths after the shift must be solo-valid, abandons shorter than 5 map points dropped, other abandons censored)."""
import argparse, csv, gzip, json, os, re, sys, random
import copy

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import make_snapshots as ms
import make_split, sources
import compare_v1_v5 as c

ms.rebuilt_boss_labels = lambda r: ["", "", "", ""]   # co-op: boss unknown everywhere
VER = re.compile(r"^v\d+\.\d+\.\d+$")


def solo_runs(r):
    """solo-shaped records (one per player) of a co-op record, or [] when it cannot be converted"""
    acts = r["map_point_history"]
    new_acts, remap, dc, m = [], {}, 0, 0
    for act in acts:
        bi = next((j for j, pt in enumerate(act) if pt["map_point_type"] == "boss"), None)
        for j in range(len(act)):
            m += 1
            remap[m] = m + dc + (1 if bi is not None and j >= bi else 0)
        if bi is not None:
            dc += 1
    out = []
    for i, p in enumerate(r["players"]):
        if p["character"] not in c.CHARS or any("-" in x["id"] for x in p["deck"]) or any("-" in x["id"] for x in p["relics"]):
            continue
        na, bad = [], False
        for act in acts:
            bi = next((j for j, pt in enumerate(act) if pt["map_point_type"] == "boss"), None)
            pts = []
            for j, pt in enumerate(act):
                ps = pt["player_stats"]
                if i >= len(ps) or ps[i].get("player_id") != p["id"]:
                    bad = True; break
                st = copy.deepcopy(ps[i])
                for k in ("cards_removed",):
                    for x in st.get(k, []):
                        if "floor_added_to_deck" in x: x["floor_added_to_deck"] = remap.get(x["floor_added_to_deck"], x["floor_added_to_deck"] + dc)
                for t in st.get("cards_transformed", []):
                    o = t.get("original_card", {})
                    if "floor_added_to_deck" in o: o["floor_added_to_deck"] = remap.get(o["floor_added_to_deck"], o["floor_added_to_deck"] + dc)
                if bi is not None and j == bi:
                    prev = pts[-1]["player_stats"][0] if pts else (na[-1][-1]["player_stats"][0] if na and na[-1] else None)
                    if prev is None or any(k not in prev for k in ("current_hp", "max_hp", "current_gold")):
                        bad = True; break
                    pts.append(dict(map_point_type="unknown", player_stats=[{k: prev[k] for k in ("current_hp", "max_hp", "current_gold")}]))
                pts.append(dict(map_point_type=pt["map_point_type"], player_stats=[st]))
            if bad:
                break
            na.append(pts)
        if bad:
            continue
        deck = [dict(x, floor_added_to_deck=remap.get(x.get("floor_added_to_deck", 1), x.get("floor_added_to_deck", 1) + dc)) if "floor_added_to_deck" in x else dict(x) for x in p["deck"]]
        rel = [dict(x, floor_added_to_deck=remap.get(x.get("floor_added_to_deck", 0), x.get("floor_added_to_deck", 0) + dc)) if "floor_added_to_deck" in x else dict(x) for x in p["relics"]]
        sr = dict(r_players := None) if False else None
        rec = dict(players=[dict(p, deck=deck, relics=rel)], map_point_history=na, win=r["win"], was_abandoned=r["was_abandoned"], build_id=r["build_id"], ascension=r["ascension"],
                   run_hash=f"{r['run_hash'][:12]}_{i}", game_mode="standard", modifiers=[], seed="", start_time=r["start_time"])
        if make_split.act_odd(rec):
            continue
        out.append(rec)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--max-records", type=int, default=0); a = ap.parse_args()
    os.chdir(os.path.dirname(HERE))
    os.makedirs("data/mp", exist_ok=True)
    seen_hash, seen_sess = set(), set()
    n_rec = n_sess = n_runs = n_rows = n_drop = 0; stats = {"parties": {}, "wins": 0, "abandoned": 0, "lens": {}}
    fo = gzip.open("data/snapshots/mp_pretrain.csv.gz", "wt", newline=""); w = csv.writer(fo); w.writerow(ms.FIELDS)
    fr = gzip.open("data/mp/mp_runs.csv.gz", "wt", newline=""); wr = csv.writer(fr); wr.writerow(["run_hash", "build_id", "character", "ascension", "floors", "win", "abandoned", "censored", "party"])
    try:
        for name, path in sources.sources():
            for line in gzip.open(path, "rt"):
                if '"players"' not in line:
                    continue
                r = json.loads(line)
                if r["game_mode"] != "standard" or r["modifiers"] or not VER.match(r["build_id"] or "") or len(r["players"]) < 2 or r["run_hash"] in seen_hash:
                    continue
                seen_hash.add(r["run_hash"]); n_rec += 1
                key = (r["seed"], r["start_time"] // 60)
                if key in seen_sess:
                    continue
                seen_sess.add(key); n_sess += 1
                runs = solo_runs(r)
                if not runs:
                    n_drop += 1
                for rec in runs:
                    floors = sum(len(x) for x in rec["map_point_history"])
                    ab = int(rec["was_abandoned"])
                    if ab and floors < 5:
                        continue
                    rows = ms.snapshots(rec, 8, random.Random(int(rec["run_hash"][:12], 16)), censored=bool(ab))
                    if not rows:
                        continue
                    for row in rows:
                        w.writerow([("|".join(row[k]) if k in ("relics", "cards", "ups") else row[k]) for k in ms.FIELDS]); n_rows += 1
                    wr.writerow([rec["run_hash"], rec["build_id"], rec["players"][0]["character"], rec["ascension"], floors, int(rec["win"]), ab, ab, len(r["players"])])
                    n_runs += 1; stats["wins"] += int(rec["win"]); stats["abandoned"] += ab
                    stats["parties"][len(r["players"])] = stats["parties"].get(len(r["players"]), 0) + 1
                    L = tuple(len(x) for x in rec["map_point_history"]); stats["lens"][str(L)] = stats["lens"].get(str(L), 0) + 1
                if a.max_records and n_rec >= a.max_records:
                    break
            print(name, "records", n_rec, "sessions", n_sess, "solo-shaped runs", n_runs, "rows", n_rows, "dropped sessions", n_drop, flush=True)
            if a.max_records and n_rec >= a.max_records:
                break
    finally:
        fo.close(); fr.close()
    stats.update(records=n_rec, sessions=n_sess, runs=n_runs, rows=n_rows, dropped_sessions=n_drop)
    stats["lens"] = dict(sorted(stats["lens"].items(), key=lambda kv: -kv[1])[:12])
    json.dump(stats, open("data/mp/mp_summary.json", "w"), indent=1); print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
