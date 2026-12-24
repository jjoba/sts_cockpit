"""Which game builds the seed -> boss rebuild (act_bosses.py) works on, tracked over time in scripts/boss_rules.json.

The rebuild is the game's own room generation, copied from sts2.dll, so it is only right for the builds that still draw rooms the way the DLL it was read from did. A patch that changes
the encounter lists, an act's room counts, the event pool or the order of draws breaks it silently: the labels come out confident and wrong. So nothing is labelled until a build has been checked
against the bosses the runs logged.

  ../sts_cockpit_venv/bin/python -I scripts/boss_rules.py status
  ../sts_cockpit_venv/bin/python -I scripts/boss_rules.py validate --seeds data/bench/run_seeds.csv.gz [--builds v0.113.0,...] [--per-build 4000]
  ../sts_cockpit_venv/bin/python -I scripts/boss_rules.py add-rules v0.113.0 act_defs_v0.113.0.json     # after gen_act_defs.py on the new game install
  ../sts_cockpit_venv/bin/python -I scripts/boss_rules.py seed-from-csv data/bench/act_bosses_validation.csv   # one-off: the 2026-11-14 validation of the old builds

Registry (scripts/boss_rules.json)
  rules    named rule sets, each an act_defs file generated from one game version (gen_act_defs.py); latest_rules is tried first
  builds   per build: rules (the set that works for it), valid_through, checked, n, rates, history
             valid_through = how many acts' bosses are reliable: 0 = the rebuild failed on this build (labels blank), 1..3 = acts 1..k match the logged bosses, 3 = all.
             An act counts only if every earlier act matched too (the later draws come from the same random stream). Not in the file, or null = never checked: labels blank.
  `final` = never checked again (builds before v0.109.0 use another generator). A build is rechecked when newer rules are registered, or (if not fully valid) when its run count grew 25%.
  A build passes an act when, over runs of ascension >= min_ascension (A0-2 shows bosses the player has not yet seen first, which depends on their history and caps the match near 75%),
  the act theme matches at >= theme and the boss matches at >= boss, with at least min_runs checked runs per act. Fewer runs than that: left as never checked (pending), tried again later.
validate tries every rule set (latest first) on every build it is given and keeps the best, so a patch that kept the old rules works with no work, and a patch that needs new defs shows as failed
until `add-rules` registers them. Act bosses outside compare_v1_v5.BOSSES (a new boss) are reported: the model's boss input would need a new column.
"""
import argparse, collections, json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
REG = os.path.join(HERE, "boss_rules.json")
_reg = None


def load(refresh=False):
    global _reg
    if _reg is None or refresh:
        _reg = json.load(open(REG))
    return _reg


def save(reg):
    global _reg
    json.dump(reg, open(REG + ".tmp", "w"), indent=1, sort_keys=False); os.replace(REG + ".tmp", REG)
    _reg = reg


def vkey(b):
    return tuple(int(x) for x in b.lstrip("v").split("-")[0].split("."))


def build_entry(build):
    return load()["builds"].get(build)


def valid_through(build):
    """acts (0-3) whose rebuilt boss can be trusted for this build; 0 for builds not checked yet"""
    e = build_entry(build)
    return int(e["valid_through"] or 0) if e else 0


def rules_for(build):
    e = build_entry(build)
    return e["rules"] if e and e.get("rules") else load()["latest_rules"]


def labels_fingerprint(builds):
    """what the rebuild means for these builds (rules and acts trusted): part of a snapshot file's fingerprint"""
    return sorted((b, rules_for(b), valid_through(b)) for b in set(builds))


def needs_check(build, runs, grow=1.25):
    """True for a build never checked, one checked before the newest rules were registered (and not marked final), or one not fully valid whose run count grew by `grow` since it was
    last seen (more runs can settle a pending build). `final` (set for the builds before v0.109.0, which use a different generator) is never checked again."""
    e = build_entry(build)
    if e is None:
        return True
    if e.get("final"):
        return False
    if load()["latest_rules"] not in e.get("rules_tried", []):
        return True
    if e.get("valid_through") == 3:
        return False
    return runs >= 100 and runs >= grow * (e.get("runs_seen") or 0)


def _rates(d, rules, per_build, min_asc, seed=0):
    import act_bosses as ab
    defs = ab.defs_for(rules)
    g = d[d.ascension >= min_asc]
    g = g.sample(min(per_build, len(g)), random_state=seed)
    c = collections.Counter()
    for r in g.itertuples():
        theme = "Overgrowth" if r.acts.startswith("ACT.OVERGROWTH") else "Underdocks"
        c["runs"] += 1
        c["theme"] += ab.act1_theme(r.seed) == theme
        o = ab.run_rooms(r.seed, r.ascension, False, theme, defs=defs)
        for i, lab in enumerate([r.boss1, r.boss2, r.boss3]):
            if not isinstance(lab, str):
                continue
            ids = [o[i]["boss"]] + ([o[i]["boss2"]] if "boss2" in o[i] else [])
            c[f"n{i + 1}"] += 1
            c[f"ok{i + 1}"] += (lab in ids) if i == 2 else (lab == ids[0])
    rates = {"theme": c["theme"] / c["runs"] if c["runs"] else None}
    for i in (1, 2, 3):
        rates[f"act{i}"] = c[f"ok{i}"] / c[f"n{i}"] if c[f"n{i}"] else None
    return rates, {"runs_checked": c["runs"], "act1": c["n1"], "act2": c["n2"], "act3": c["n3"]}


def decide(rates, n, th):
    """(valid_through or None if pending, why)"""
    if n["runs_checked"] < th["min_runs"]:
        return None, f"pending: {n['runs_checked']} runs at A{th['min_ascension']}+ (need {th['min_runs']})"
    if rates["theme"] < th["theme"]:
        return 0, f"act theme matches {rates['theme']:.3f} < {th['theme']}"
    through = 0
    for i in (1, 2, 3):
        if n[f"act{i}"] < th["min_runs"]:
            return (through or None), f"pending: only {n[f'act{i}']} runs with a logged act {i} boss (need {th['min_runs']})"
        if rates[f"act{i}"] < th["boss"]:
            return through, f"act {i} boss matches {rates[f'act{i}']:.3f} < {th['boss']}"
        through = i
    return 3, "all acts match"


def validate(seeds, builds=None, per_build=4000, update=True, verbose=True):
    import pandas as pd
    reg = load(True)
    th = reg["thresholds"]
    d = pd.read_csv(seeds)
    d = d[d.acts.isin(["ACT.OVERGROWTH|ACT.HIVE|ACT.GLORY", "ACT.UNDERDOCKS|ACT.HIVE|ACT.GLORY"])]
    todo = sorted(builds or d.build_id.unique(), key=vkey)
    names = sorted(reg["rules"], key=vkey, reverse=True)   # newest rule set first
    out = {}
    for b in todo:
        g = d[d.build_id == b]
        best = None
        for rn in names:
            rates, n = _rates(g, rn, per_build, th["min_ascension"]) if len(g[g.ascension >= th["min_ascension"]]) else ({"theme": 0, "act1": None, "act2": None, "act3": None}, {"runs_checked": 0, "act1": 0, "act2": 0, "act3": 0})
            vt, why = decide(rates, n, th)
            if best is None or (vt or 0) > (best[0] or 0):
                best = (vt, why, rn, rates, n)
            if vt == 3:
                break
        vt, why, rn, rates, n = best
        out[b] = dict(valid_through=vt, rules=rn, why=why, rates=rates, n=n)
        if verbose:
            print(f"{b:10s} rules {rn}  valid_through {vt}  {why}  rates { {k: (round(v, 3) if v is not None else None) for k, v in rates.items()} }  n {n['runs_checked']}", flush=True)
        if update:
            e = reg["builds"].setdefault(b, {})
            e.update(rules=rn, valid_through=vt, rules_tried=names, runs_seen=int(len(g)), checked=time.strftime("%Y-%m-%d"), rates={k: (round(v, 4) if v is not None else None) for k, v in rates.items()}, n=n, why=why)
            h = e.setdefault("history", [])
            if not h or (h[-1]["rules"], h[-1]["valid_through"]) != (rn, vt):
                h.append(dict(date=time.strftime("%Y-%m-%d"), rules=rn, valid_through=vt, why=why, runs_checked=n["runs_checked"]))
    if update:
        save(reg)
    return out


def new_bosses(builds=None):
    """boss ids the registry's rules produce that the model's boss input (compare_v1_v5.BOSSES) has no column for"""
    import act_bosses as ab, compare_v1_v5 as c
    known = {b for acts in c.BOSSES for b in acts}
    out = set()
    for rn in load()["rules"]:
        for act in ("Overgrowth", "Underdocks", "Hive", "Glory"):
            out |= {e["id"] for e in ab.defs_for(rn)[act]["encounters"] if e["room"] == 3} - known
    return sorted(out)


def seed_from_csv(path):
    import pandas as pd
    reg = load(True)
    th = reg["thresholds"]
    v = pd.read_csv(path)
    for b, g in v[v.band != "A0-2"].groupby("build"):
        runs = g.runs.sum()
        rates = {"theme": float((g.theme * g.runs).sum() / runs)}
        n = {"runs_checked": int(runs)}
        for i in (1, 2, 3):
            ni = g[f"n{i}"].sum(); n[f"act{i}"] = int(ni)
            rates[f"act{i}"] = float((g[f"act{i}"].fillna(0) * g[f"n{i}"]).sum() / ni) if ni else None
        vt, why = decide(rates, n, th)
        reg["builds"][b] = dict(rules=reg["latest_rules"], valid_through=vt, rules_tried=[reg["latest_rules"]], final=bool(vt == 0 and vkey(b) < (0, 109, 0)), checked="2026-11-14", rates={k: (round(x, 4) if x is not None else None) for k, x in rates.items()}, n=n, why=why,
                                first_seen="2026-11-14 (seeded)", history=[dict(date="2026-11-14", rules=reg["latest_rules"], valid_through=vt, why=why, runs_checked=n["runs_checked"])])
        print(b, vt, why)
    save(reg)


def status():
    reg = load(True)
    print("rules:", {k: v["defs"] for k, v in reg["rules"].items()}, "latest:", reg["latest_rules"], "thresholds:", reg["thresholds"])
    for b in sorted(reg["builds"], key=vkey):
        e = reg["builds"][b]
        r = e.get("rates") or {}
        print(f"  {b:10s} valid_through {str(e.get('valid_through')):4s} rules {e.get('rules')}  checked {e.get('checked')}  {e.get('why', '')}")


if __name__ == "__main__":
    sys.path.insert(0, HERE)
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    v = sub.add_parser("validate"); v.add_argument("--seeds", default="data/bench/run_seeds.csv.gz"); v.add_argument("--builds", default=""); v.add_argument("--per-build", type=int, default=4000)
    r = sub.add_parser("add-rules"); r.add_argument("name"); r.add_argument("defs")
    s = sub.add_parser("seed-from-csv"); s.add_argument("csv")
    a = ap.parse_args()
    if a.cmd == "status":
        status()
    elif a.cmd == "validate":
        validate(a.seeds, [x for x in a.builds.split(",") if x] or None, a.per_build)
    elif a.cmd == "add-rules":
        reg = load(True)
        assert os.path.exists(os.path.join(HERE, a.defs)), "put the defs file in scripts/ first"
        reg["rules"][a.name] = dict(defs=a.defs, added=time.strftime("%Y-%m-%d")); reg["latest_rules"] = a.name
        save(reg); print("registered", a.name, "as the latest rules; run validate for the builds that should use it")
    elif a.cmd == "seed-from-csv":
        seed_from_csv(a.csv)
