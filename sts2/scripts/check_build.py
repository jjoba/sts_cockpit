"""Build check: do the act lengths of a game build match the constants the survival model and the UI hard-code?

  ../sts_cockpit_venv/bin/python -I scripts/check_build.py [--builds newest|all|v0.111.0,v0.112.0] [--max-runs 30000] [--tol 0.01] [--json out.json]

Standing condition of the survival-head decision (outstanding_experiments.md): the model hard-codes act ends 17, 33, 48 (+1 for the second act-3 boss at A10 and above, +2 for Golden Compass
from act 2 on) in `set_net.ACT_ENDS`, `set_net.N_FLOORS`, `compare_v1_v5` (canonical floor) and the UI. Run this before training or serving on any new build; exit code 1 when a check fails.

Per build (solo, standard, unmodded, not abandoned, deduplicated by run_hash, first --max-runs runs of the build) it reads each run's `map_point_history` and checks:
  1. act 1 has 17 map points (end 17), for every run that finished act 1
  2. act 2 has 16 map points without RELIC.GOLDEN_COMPASS and 18 with it (end 33 / 35), for every run that finished act 2; and the compass is the only cause of an 18-point act 2
  3. act 3 has 15 map points below A10 and 16 at A10 and above (second act-3 boss), +0 for the compass (the extra rooms are in act 2), for every winner
  4. the second boss appears from A10 (share of finished act-3 runs with 16 points at A10+ against below A10)
  5. runs fit the hazard head (at most --tol of runs reach set_net.N_FLOORS floors; a handful of odd runs with 60-200 floors exist) and the constants in set_net.ACT_ENDS are (17, 33, 48)
A check passes when at least 1 - --tol of the runs that can be tested agree (the ascension and compass rules have rare exceptions: 42 of 25,139 runs at the 2026-11-27 check)."""
import argparse, glob, gzip, json, os, re, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sources as src
import boss_rules as br

VERSION = re.compile(r"^v(\d+)\.(\d+)\.(\d+)$")
MOD = re.compile(r'"(?:CARD|RELIC)\.[A-Z0-9_]*-')
COMPASS = "RELIC.GOLDEN_COMPASS"
EXPECT = dict(a1=17, a2=16, a2_compass=18, a3=15, a3_double=16, double_from=10)


def seen(v):
    k, n = np.unique(v, return_counts=True)
    return {int(a): int(b) for a, b in zip(k, n) if b >= 5}   # lengths with at least 5 runs


def runs_of(build, max_runs):
    seen, n = set(), 0
    files = [(nm, p) for nm, p in src.sources() if build in nm or nm.startswith(("delta", "missing"))]
    for nm, p in files:
        for line in gzip.open(p, "rt"):
            if f'"{build}"' not in line:
                continue
            if MOD.search(line):
                continue
            r = json.loads(line)
            if r["build_id"] != build or len(r["players"]) != 1 or r["game_mode"] != "standard" or r["modifiers"] or r["was_abandoned"]:
                continue
            if r["run_hash"] in seen:
                continue
            seen.add(r["run_hash"]); n += 1
            yield r
            if n >= max_runs:
                return


def check_build(build, max_runs, tol):
    a1, a2, a3, tot = [], [], [], []
    for r in runs_of(build, max_runs):
        lens = [len(a) for a in r["map_point_history"]]
        asc = int(r["ascension"]); comp = any(x["id"] == COMPASS for x in r["players"][0]["relics"])
        tot.append(sum(lens))
        if len(lens) >= 2:
            a1.append(lens[0])
        if len(lens) >= 3 or (r["win"] and len(lens) >= 2):
            a2.append((lens[1], comp))
        if r["win"] and len(lens) >= 3:
            a3.append((lens[2], asc, comp))
    res, ok = {}, True

    def rate(name, agree, total, note=""):
        nonlocal ok
        frac = agree / total if total else float("nan")
        passed = bool(total >= 100 and frac >= 1 - tol)
        ok &= passed or total < 100
        res[name] = dict(agree=int(agree), total=int(total), share=None if not total else round(frac, 5), passed=passed if total >= 100 else None, note=note)

    rate("act1_length_17", sum(x == EXPECT["a1"] for x in a1), len(a1), f"act 1 lengths seen: {seen(a1)}" if a1 else "no data")
    rate("act2_length_16_or_18_by_compass", sum(l == (EXPECT["a2_compass"] if c else EXPECT["a2"]) for l, c in a2), len(a2),
         f"act 2 lengths seen: {seen([l for l, _ in a2])}; compass runs {sum(c for _, c in a2)}" if a2 else "no data")
    rate("act3_length_15_or_16_by_ascension", sum(l == (EXPECT["a3_double"] if asc >= EXPECT["double_from"] else EXPECT["a3"]) for l, asc, _ in a3), len(a3),
         f"act 3 lengths (winners): {seen([l for l, _, _ in a3])}" if a3 else "no data")
    import set_net
    res["constants"] = dict(set_net_ACT_ENDS=list(set_net.ACT_ENDS), expected=[17, 33, 48], passed=tuple(set_net.ACT_ENDS) == (17, 33, 48), N_FLOORS=set_net.N_FLOORS, longest_run=int(max(tot)) if tot else 0,
                            share_runs_beyond_N_FLOORS=round(float(np.mean(np.array(tot) >= set_net.N_FLOORS)), 5) if tot else 0.0)
    res["constants"]["fits"] = bool(res["constants"]["share_runs_beyond_N_FLOORS"] <= tol)
    ok &= res["constants"]["passed"] and res["constants"]["fits"]
    res["runs_used"] = len(a1)
    return ok, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--builds", default="newest"); ap.add_argument("--max-runs", type=int, default=30000); ap.add_argument("--tol", type=float, default=0.01); ap.add_argument("--json", default="")
    a = ap.parse_args()
    import pandas as pd
    ix = pd.read_csv("data/index/runs_index.csv.gz", usecols=["build_id", "modded"])
    builds = sorted(ix[ix["modded"] == 0]["build_id"].unique(), key=br.vkey)
    want = builds[-1:] if a.builds == "newest" else builds if a.builds == "all" else a.builds.split(",")
    allok, out = True, {}
    for b in want:
        ok, res = check_build(b, a.max_runs, a.tol)
        allok &= ok; out[b] = dict(ok=ok, **res)
        print(f"\n== {b}: {'OK' if ok else 'MISMATCH'} (runs read {res['runs_used']}) ==")
        for k, v in res.items():
            if isinstance(v, dict) and "share" in v:
                print(f"  {k:36s} {v['agree']}/{v['total']} = {v['share']}  {'PASS' if v['passed'] else ('n/a' if v['passed'] is None else 'FAIL')}  {v['note']}")
        print(f"  constants: set_net.ACT_ENDS {res['constants']['set_net_ACT_ENDS']}, N_FLOORS {res['constants']['N_FLOORS']}, longest run {res['constants']['longest_run']} floors, {res['constants']['share_runs_beyond_N_FLOORS']} of runs reach N_FLOORS or more: "
              f"{'PASS' if res['constants']['passed'] and res['constants']['fits'] else 'FAIL'}")
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)
    print("\nBUILD CHECK", "PASSED" if allok else "FAILED: do not train or serve on this build until the act constants are updated")
    sys.exit(0 if allok else 1)


if __name__ == "__main__":
    main()
