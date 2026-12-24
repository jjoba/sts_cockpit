"""Multiplayer step 1 (outstanding_experiments.md, 'EXPERIMENT: multiplayer data'): one row per co-op SESSION instead of one per uploaded record.

  ../sts_cockpit_venv/bin/python -I scripts/mp_sessions.py        -> data/mp/sessions.csv.gz, data/mp/sessions_summary.json

Every co-op session is uploaded once per player with identical content, so run_hash dedupe does not collapse it. A session is keyed by (seed, start_time // 60); the records of a key are checked to agree
(win, abandoned, floors per act, build, party size, same characters): `consistent` is False when they do not (two sessions sharing a seed and minute, or an edited upload). Rows keep every player's
character, and the deck size / relic count per player of the first record. Standard, unmodded, released-build runs only (as the solo split). Multiplayer = more than one entry in `players`."""
import csv, gzip, json, os, re, sys
from collections import defaultdict, Counter

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import sources

VER = re.compile(r"^v\d+\.\d+\.\d+$")
os.chdir(os.path.dirname(HERE))
sess = {}; seen_hash = set(); n_rec = 0   # key -> [first-record fields, set of signatures, records]; only compact fields are kept (full records blew the memory of the first attempt)
for name, path in sources.sources():
    for line in gzip.open(path, "rt"):
        r = json.loads(line)
        if r["game_mode"] != "standard" or r["modifiers"] or not VER.match(r["build_id"] or "") or len(r["players"]) < 2 or r["run_hash"] in seen_hash:
            continue
        seen_hash.add(r["run_hash"]); n_rec += 1
        sg = (r["win"], r["was_abandoned"], tuple(len(a) for a in r["map_point_history"]), r["build_id"], len(r["players"]), tuple(sorted(p["character"] for p in r["players"])))
        k = (r["seed"], r["start_time"] // 60)
        if k not in sess:
            sess[k] = [dict(build_id=r["build_id"], ascension=r["ascension"], start_time=r["start_time"], n_players=len(r["players"]), win=int(r["win"]), abandoned=int(r["was_abandoned"]),
                            acts="|".join(str(len(a)) for a in r["map_point_history"]), chars="|".join(sorted(p["character"].split(".")[-1] for p in r["players"])),
                            deck_sizes="|".join(str(len(p["deck"])) for p in r["players"]), source=name), set(), 0]
        sess[k][1].add(sg); sess[k][2] += 1
    print(name, "records so far", n_rec, "sessions", len(sess), flush=True)
os.makedirs("data/mp", exist_ok=True)
rows = [dict(session=f"{k[0]}:{k[1]}", records=v[2], consistent=int(len(v[1]) == 1), **v[0]) for k, v in sess.items()]
with gzip.open("data/mp/sessions.csv.gz", "wt", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
import pandas as pd
d = pd.DataFrame(rows); fin = d[d.abandoned == 0]
summ = dict(records=n_rec, sessions=len(d), consistent_share=float(d.consistent.mean()), records_per_session=d.records.value_counts().sort_index().to_dict(), by_party=d.n_players.value_counts().sort_index().to_dict(),
            win_by_party_finished={int(k): float(v) for k, v in fin.groupby("n_players").win.mean().items()}, abandoned_share=float(d.abandoned.mean()), sessions_by_build=d.build_id.value_counts().to_dict(),
            full_party_records=float((d.records == d.n_players).mean()))
json.dump(summ, open("data/mp/sessions_summary.json", "w"), indent=1, default=int); print(json.dumps(summ, indent=1, default=int))
