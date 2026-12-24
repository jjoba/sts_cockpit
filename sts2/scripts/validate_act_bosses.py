"""Checks act_bosses.py against the bosses the runs logged (data/bench/run_seeds.csv.gz, solo runs, standard act themes only).

  ../sts_cockpit_venv/bin/python -I scripts/validate_act_bosses.py [--per-build 8000]

Writes data/bench/act_bosses_validation.csv: per build and ascension band, the match rate of the act theme, act 1, act 2 and act 3 boss.
Act 3 at A10 and above logs the second boss for most runs (the last one fought), so there it counts a match when the logged boss is either of the two rebuilt ones.
"""
import argparse, collections, os, sys
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from act_bosses import act1_theme, run_rooms

ap = argparse.ArgumentParser(); ap.add_argument("--per-build", type=int, default=8000)
a = ap.parse_args()
d = pd.read_csv("data/bench/run_seeds.csv.gz")
d = d[d.acts.isin(["ACT.OVERGROWTH|ACT.HIVE|ACT.GLORY", "ACT.UNDERDOCKS|ACT.HIVE|ACT.GLORY"])]
band = lambda x: "A0-2" if x <= 2 else "A3-7" if x <= 7 else "A8-9" if x <= 9 else "A10"
rows = collections.defaultdict(lambda: collections.Counter())
for b, g in d.groupby("build_id"):
    g = g.sample(min(a.per_build, len(g)), random_state=0)
    for r in g.itertuples():
        theme = "Overgrowth" if r.acts.startswith("ACT.OVERGROWTH") else "Underdocks"
        k = (b, band(r.ascension))
        c = rows[k]; c["runs"] += 1
        c["theme"] += act1_theme(r.seed) == theme
        o = run_rooms(r.seed, r.ascension, False, theme)
        for i, lab in enumerate([r.boss1, r.boss2, r.boss3]):
            if not isinstance(lab, str):
                continue
            ids = [o[i]["boss"]] + ([o[i]["boss2"]] if "boss2" in o[i] else [])
            c[f"n{i + 1}"] += 1
            c[f"ok{i + 1}"] += (lab in ids) if i == 2 else (lab == ids[0])
out = []
for (b, bd), c in sorted(rows.items()):
    out.append({"build": b, "band": bd, "runs": c["runs"], "theme": c["theme"] / c["runs"], "act1": c["ok1"] / c["n1"] if c["n1"] else None, "n1": c["n1"],
                "act2": c["ok2"] / c["n2"] if c["n2"] else None, "n2": c["n2"], "act3": c["ok3"] / c["n3"] if c["n3"] else None, "n3": c["n3"]})
res = pd.DataFrame(out); res.to_csv("data/bench/act_bosses_validation.csv", index=False)
pd.set_option("display.width", 200); print(res.round(3).to_string(index=False))
