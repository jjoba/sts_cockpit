"""Watches the game builds in the data: new builds, changed content, what the boss rebuild covers, and where the finetune pool should start.

  ../sts_cockpit_venv/bin/python -I scripts/build_watch.py [--finetune-from auto|vX.Y.Z] [--min-epoch-runs 40000] [--dry-run]

Reads data/index/runs_index.csv.gz and data/index/build_content.json (make_split.py index), keeps scripts/boss_rules.json (the per-build registry, see boss_rules.py) and writes
data/pipeline/build_flags.json. Prints one FLAG line per thing worth a look. Per build it records: runs (solo standard, unmodded), first_seen, and for builds after the baseline build the
card and relic ids that no earlier build had ("new content").

Epochs (--finetune-from auto). A balance patch changes what the cards are worth, so the finetune/test pool should start at the newest build that changed content, once there are enough runs
of it. A build after `baseline_build` (registry; v0.111.0, the build the current model was set up on) is an epoch start when it brings at least --new-ids card or relic ids no earlier build had
(each in at least --new-id-runs of its runs). The pool starts at the newest epoch start that has --min-epoch-runs runs from that build onwards (all later builds count), else at the previous
one, and at the baseline if none qualify. Everything before it is pretrain. A build with new content but too few runs is flagged and waits: it stays in the pool as ordinary finetune/test data
meanwhile. Pass an explicit build to --finetune-from to override; edit "epoch_start" in boss_rules.json (true/false) to override the detection for one build.
Balance patches that change numbers but no ids cannot be seen from the data this way: for those set "epoch_start": true on the build by hand.
"""
import argparse, json, os, sys, time

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import boss_rules as br

D = "data"
OUT = f"{D}/pipeline/build_flags.json"


def sync(finetune_from="auto", min_epoch_runs=40000, new_ids=3, new_id_runs=20, save=True, today=None):
    today = today or time.strftime("%Y-%m-%d")
    reg = br.load(True)
    ix = pd.read_csv(f"{D}/index/runs_index.csv.gz", usecols=["run_hash", "build_id", "modded", "character"])
    runs = ix[ix["modded"] == 0].groupby("build_id").size().to_dict()
    content = json.load(open(f"{D}/index/build_content.json"))
    base = reg.get("baseline_build", "v0.111.0")
    builds = sorted(runs, key=br.vkey)
    flags, seen_ids = [], {"cards": set(), "relics": set()}
    first_new = [b for b in builds if b not in reg["builds"] or reg["builds"][b].get("first_seen", "")[:10] == today]
    for b in builds:
        e = reg["builds"].setdefault(b, {"rules": None, "valid_through": None})
        e["runs"] = int(runs[b])
        if "first_seen" not in e:
            e["first_seen"] = today
        c = content.get(b, {"cards": {}, "relics": {}})
        here = {k: {i for i, n in c[k].items() if n >= new_id_runs} for k in ("cards", "relics")}
        if br.vkey(b) > br.vkey(base):
            new = {k: sorted(here[k] - seen_ids[k]) for k in here}
            e["new_content"] = {"cards": new["cards"], "relics": new["relics"]}
            if "epoch_start" not in e or e.get("epoch_auto", False):
                e["epoch_start"], e["epoch_auto"] = len(new["cards"]) + len(new["relics"]) >= new_ids, True
            if new["cards"] or new["relics"]:
                flags.append(f"{b}: new content, {len(new['cards'])} cards {new['cards'][:8]}, {len(new['relics'])} relics {new['relics'][:8]}"
                             + (" -> epoch start" if e["epoch_start"] else ""))
        elif b == base:
            e["epoch_start"], e["epoch_auto"] = True, False
        for k in seen_ids:
            seen_ids[k] |= here[k]
    for b in first_new:
        if br.vkey(b) >= br.vkey(base):   # older builds that were simply not in the first registry are not news
            flags.append(f"{b}: new build, {runs[b]} runs")
    import compare_v1_v5 as c
    unk = ix[(ix["modded"] == 0) & ~ix["character"].isin(c.CHARS)]
    for (b, ch), n in unk.groupby(["build_id", "character"]).size().items():
        if br.vkey(b) > br.vkey(base) and n >= 100:
            flags.append(f"{b}: {n} runs of {ch}, which is not one of the model's characters {[x.replace('CHARACTER.', '') for x in c.CHARS]}: they are left out of finetune/test; the model needs a new "
                         f"character input (compare_v1_v5.CHARS), its cards and a retrain from scratch before it can score them")
    # the finetune pool start
    cands = [b for b in builds if reg["builds"][b].get("epoch_start")]
    cum = {b: sum(runs[x] for x in builds if br.vkey(x) >= br.vkey(b)) for b in builds}
    if finetune_from == "auto":
        ok = [b for b in cands if cum[b] >= min_epoch_runs and br.vkey(b) >= br.vkey(base)]
        start = ok[-1] if ok else base
        waiting = [b for b in cands if br.vkey(b) > br.vkey(start)]
        for b in waiting:
            flags.append(f"{b}: epoch start waiting for data, {cum[b]} runs of {min_epoch_runs} needed; the pool still starts at {start}")
        if start != base or ok:
            flags.append(f"finetune/test pool starts at {start} ({cum[start]} runs from there on), everything earlier is pretrain")
    else:
        start = finetune_from
    # boss rebuild coverage of the pool
    for b in builds:
        if br.vkey(b) < br.vkey(start):
            continue
        vt = reg["builds"][b].get("valid_through")
        if vt is None:
            flags.append(f"{b}: boss rebuild not checked yet ({runs[b]} runs in the pool): its boss inputs are blank until it is")
        elif vt < 3:
            flags.append(f"{b}: boss rebuild valid through act {vt} only ({reg['builds'][b].get('why')}): {'blank' if vt == 0 else 'later acts blank'}; it needs new rules (gen_act_defs.py on the new game "
                         f"install, then boss_rules.py add-rules and validate)")
    newboss = br.new_bosses() if os.path.exists(os.path.join(HERE, "compare_v1_v5.py")) else []
    if newboss:
        flags.append(f"boss ids with no column in compare_v1_v5.BOSSES: {newboss} (the boss input needs widening, a new model input size)")
    newcards = sorted({i for b in builds if br.vkey(b) > br.vkey(base) for i in reg["builds"][b].get("new_content", {}).get("cards", [])})
    if newcards:
        flags.append(f"cards new since {base}: {newcards[:12]}. If any is a power card, rerun scripts/stack_check.py (hard_caps.json lists the powers whose second copy does nothing).")
    if save:
        br.save(reg)
        os.makedirs(os.path.dirname(OUT), exist_ok=True)
        json.dump(dict(date=today, finetune_from=start, runs=runs, flags=flags, min_epoch_runs=min_epoch_runs), open(OUT, "w"), indent=1)
    return dict(finetune_from=start, flags=flags, runs=runs)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--finetune-from", default="auto")
    ap.add_argument("--min-epoch-runs", type=int, default=40000)
    ap.add_argument("--new-ids", type=int, default=3)
    ap.add_argument("--new-id-runs", type=int, default=20)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    r = sync(a.finetune_from, a.min_epoch_runs, a.new_ids, a.new_id_runs, save=not a.dry_run)
    for f in r["flags"]:
        print("FLAG", f)
    print("FINETUNE_FROM", r["finetune_from"])
