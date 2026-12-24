"""The sts2 pipeline: new Spire Codex runs in, a benchmarked and (if it is not worse) promoted win-prediction model out.

  ../sts_cockpit_venv/bin/python -I scripts/pipeline.py                 # everything that is out of date, in order
  ../sts_cockpit_venv/bin/python -I scripts/pipeline.py --status        # what is up to date and what would run, nothing is executed
  ../sts_cockpit_venv/bin/python -I scripts/pipeline.py --no-pull       # reprocess and retrain what is already on disk
  ../sts_cockpit_venv/bin/python -I scripts/pipeline.py --from snapshots --to vocab --force snapshots

Stages (each runs only when its inputs changed since it last finished; state in data/pipeline/state.json, logs in data/pipeline/logs/)
  pull       scripts/pull_data.py       download the per-patch exports that are new or grew (manifest size check), into data/raw
  index      scripts/make_split.py index one light row per run, cached per source file (only new or changed files are reread), modded runs flagged
  builds     scripts/build_watch.py     flags new builds and new content (card/relic ids no earlier build had), keeps the per-build registry (scripts/boss_rules.json) and works out where
                                         the finetune/test pool starts (--finetune-from auto: the newest build epoch with --min-epoch-runs runs; older builds are pretrain)
  split      scripts/make_split.py split pretrain (builds below the pool start) / finetune / test (newest 15% by time of the pool), solo standard runs, modded runs dropped
  bosses     scripts/scan_seeds.py + boss_rules.py validate   checks the seed -> boss rebuild against the logged bosses for builds not checked yet (or when newer rules exist); only builds
                                         it works on (boss_rules.json, per act) get boss labels, the rest are blank = unknown
  preflight  (in this file)             the flags of this run: new builds, new content, boss rebuild coverage of the pool, a test set too small to judge models on
  snapshots  scripts/make_snapshots.py  state rows per split: pretrain 4 floors/run, finetune and test at 4 floors/run (for the train/val cut) and at every floor
  vocab      scripts/pretrain_finetune.py vocab          card and relic vocabulary (pretrain + finetune train rows)
  support    scripts/copy_support.py    copy support, allowed cards per character (used by the training controls and the bench)
  decisions  scripts/extract_decisions.py  card and relic pick decisions of the test runs (the bench's pick agreement)
  train      scripts/train_all.py       candidate model (default V6 fliphard, seed 0), saved as model_objects/runs/<name>_<fingerprint>.pt; skipped if that file exists
  evaluate   scripts/interaction_bench.py  the candidate against the current production model on the NEW test set (every state of every test run); metrics, picks, copies, upgrades
  promote    (in this file)             the candidate becomes model_objects/production/current.pt if its mean every-state log loss over the 3 heads is not worse than production's
                                         by more than --tol (first run: always) AND, for models with enchantment inputs (V8, V9), its enchantment effects are not erratic (scripts/enchant_effects.py,
                                         run in evaluate: near-worst single-row swing from enchanting a card at most --ench-ratio times production's); the old model is archived in model_objects/production/archive/

Game patches: builds and bosses are what catch them. A new build shows up as a FLAG; its boss labels stay blank until the rebuild is validated on it (automatic once it has 100+ A3+ runs); a patch
that changes the encounter lists fails that check and says so, and then needs `gen_act_defs.py` on the new install + `boss_rules.py add-rules` (act_bosses.py keeps one rule set per game version
and boss_rules.json records which builds each one works on, with the dates and rates). A patch that adds cards/relics starts a new epoch once it has enough runs: the pool narrows to it.

Upstream changes cascade: a stage's fingerprint is made of its upstream stages' fingerprints, the code that produces it and its parameters. The production model, its
metrics and the data it was trained on are in model_objects/production/current.json.

Training recipe (see controls.py): flip = an upgraded copy never scores below the plain one; hard = the cards whose power cannot stack (data/bench/hard_caps.json, from the game code
by scripts/stack_check.py) are worth nothing beyond one copy. Notes for a new game patch: the boss rebuild (act_bosses.py) and hard_caps.json are version bound, preflight says when a
build in the data is newer than the rules.
"""
import argparse, glob, hashlib, json, os, re, shutil, subprocess, sys, time

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.chdir(os.path.dirname(HERE))   # the project folder (sts2/): every script uses paths relative to it
import sources as src
import boss_rules as br
import build_watch as bw

D, M, B = "data", "model_objects", "data/bench"
P = f"{D}/pipeline"
STATE = f"{P}/state.json"
PROD = f"{M}/production"
PY = [sys.executable, "-I"]
STAGES = ["pull", "index", "builds", "split", "bosses", "preflight", "snapshots", "vocab", "support", "decisions", "train", "evaluate", "promote"]
SNAP_JOBS = [("pretrain", 4, ""), ("finetune", 4, ""), ("test", 4, ""), ("finetune", 999, "_all"), ("test", 999, "_all")]   # (split, floors per run, file suffix)
CODE = dict(
    index=["make_split.py", "sources.py"], split=["make_split.py"], snapshots=["make_snapshots.py", "act_bosses.py", "act_defs_*.json", "sources.py"],
    vocab=["pretrain_finetune.py", "compare_v1_v5.py"], support=["copy_support.py", "compare_v1_v5.py", "pretrain_finetune.py"],
    decisions=["extract_decisions.py", "make_snapshots.py", "act_bosses.py", "act_defs_*.json"],
    train=["train_all.py", "controls.py", "compare_v1_v5.py", "pretrain_finetune.py"], evaluate=["interaction_bench.py", "bench_combos.py", "extra_copy_audit.py", "enchant_effects.py"])


def sha(*parts):
    h = hashlib.sha1()
    for p in parts:
        h.update(str(p).encode()); h.update(b"\0")
    return h.hexdigest()[:16]


def file_sha(path):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()[:16]


def code_sha(stage):
    files = [g for f in CODE.get(stage, []) for g in sorted(glob.glob(f"{HERE}/{f}"))]
    return sha(*[file_sha(f) for f in files])


def load_state():
    return json.load(open(STATE)) if os.path.exists(STATE) else {}


def save_state(st):
    os.makedirs(P, exist_ok=True)
    json.dump(st, open(STATE + ".tmp", "w"), indent=1); os.replace(STATE + ".tmp", STATE)


def run(cmd, log):
    """run a script, stream its output into the log (and the screen), raise on failure"""
    os.makedirs(os.path.dirname(log), exist_ok=True)
    print("   $", " ".join(cmd[2:] if cmd[:2] == PY else cmd), flush=True)
    with open(log, "a") as lf:
        lf.write("$ " + " ".join(cmd) + "\n")
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        tail = []
        for line in p.stdout:
            lf.write(line); lf.flush(); tail = (tail + [line])[-6:]
        if p.wait():
            raise SystemExit(f"FAILED ({p.returncode}): {' '.join(cmd)}\n  log: {log}\n" + "".join(tail))


def split_info():
    sp = pd.read_csv(f"{D}/splits/split.csv.gz", usecols=lambda c: c in ("run_hash", "source", "build_id", "split", "censored"))
    if "censored" not in sp:   # a split written before the censoring column existed: nothing censored
        sp["censored"] = 0
    return sp


def snap_fp(sp, split, floors, suffix):
    g = sp[sp["split"] == split].sort_values("run_hash")
    return sha(split, floors, suffix, pd.util.hash_pandas_object(g[["run_hash", "source", "censored"]], index=False).sum(), code_sha("snapshots"), br.labels_fingerprint(g["build_id"].unique()))


class Ctx:
    def __init__(self, a):
        self.a = a
        self.st = load_state()
        self._ff = None
        self.tok = {}        # stage -> fingerprint token of this invocation (the state's one for stages that are up to date)
        self.run_id = time.strftime("%Y%m%d-%H%M%S")

    # ---- fingerprints: token = hash(upstream tokens, own code, parameters); None = not computable until upstream has run
    def token(self, stage):
        a = self.a
        up = lambda *s: [self.tok.get(x) or self.st.get(x, {}).get("fp") for x in s]
        if stage == "pull":
            return None
        if stage == "index":
            return sha(src.signature(), code_sha("index"))
        if stage == "split":
            return sha(up("index"), self.finetune_from(), a.abandon_min_floor, a.abandon_loss_floor, a.test_frac, code_sha("split"))
        if stage == "preflight":
            return sha(up("split"))
        if stage == "snapshots":
            if not os.path.exists(f"{D}/splits/split.csv.gz"):
                return None
            sp = split_info()
            self.snap_fps = {f"{s}{suf}": snap_fp(sp, s, f, suf) for s, f, suf in SNAP_JOBS}
            return sha(sorted(self.snap_fps.items()))
        if stage == "vocab":
            return sha(up("snapshots"), code_sha("vocab"))
        if stage == "support":
            return sha(up("snapshots", "vocab"), code_sha("support"))
        if stage == "decisions":
            if not os.path.exists(f"{D}/splits/split.csv.gz"):
                return None
            sp = split_info(); g = sp[sp["split"] == "test"].sort_values("run_hash")
            return sha(pd.util.hash_pandas_object(g[["run_hash", "source", "censored"]], index=False).sum(), code_sha("decisions"), br.labels_fingerprint(g["build_id"].unique()))
        if stage == "train":
            hc = file_sha(f"{B}/hard_caps.json") if os.path.exists(f"{B}/hard_caps.json") else "-"
            return sha(up("snapshots", "vocab", "support"), a.features, a.variant, a.seed, hc, code_sha("train"))
        if stage == "evaluate":
            return sha(up("train", "decisions"), a.bench, code_sha("evaluate"))
        if stage == "promote":
            return sha(up("evaluate"), a.promote, a.tol)

    def finetune_from(self):
        """the first build of the finetune/test pool: --finetune-from, or (auto) the newest build epoch with enough runs, see build_watch.py"""
        if self._ff is None:
            self._ff = self.a.finetune_from if self.a.finetune_from != "auto" else bw.sync("auto", self.a.min_epoch_runs, save=False)["finetune_from"]
        return self._ff

    def prod_id(self):
        j = f"{PROD}/current.json"
        return json.load(open(j)).get("candidate", "-") if os.path.exists(j) else "-"

    def cand_name(self):
        return f"{self.a.features}_{self.a.variant}_s{self.a.seed}_{self.token('train') or 'pending'}"

    def boss_pending(self):
        if not os.path.exists(f"{D}/splits/split.csv.gz"):
            return {}
        sp = split_info()
        runs = sp.groupby("build_id").size().to_dict()
        return {b: n for b, n in runs.items() if br.needs_check(b, n)}

    def outputs(self, stage):
        if stage == "index":
            return [f"{D}/index/runs_index.csv.gz"]
        if stage == "split":
            return [f"{D}/splits/split.csv.gz"]
        if stage == "snapshots":
            return [f"{D}/snapshots/{s}{suf}.csv.gz" for s, f, suf in SNAP_JOBS]
        if stage == "vocab":
            return [f"{D}/pretrain_vocab.json"]
        if stage == "support":
            return [f"{B}/copy_caps.json", f"{B}/allowed.json", f"{B}/copy_support.npz"]
        if stage == "decisions":
            return [f"{B}/test_card_decisions.csv.gz", f"{B}/test_relic_decisions.csv.gz", f"{B}/test_run_info.csv.gz"]
        if stage == "train":
            return [f"{M}/runs/{self.cand_name()}.pt"]
        if stage == "evaluate":
            return [f"{M}/bench/pipeline_{self.cand_name()}/metrics.csv", f"{M}/bench/pipeline_{self.cand_name()}/enchant_effects_summary.csv"]
        if stage == "promote":
            return [f"{PROD}/current.pt", f"{PROD}/current.json"]
        return []

    def stale(self, stage):
        """(is stale, why)"""
        if stage in self.a.force_stages or "all" in self.a.force_stages:
            return True, "forced"
        if stage == "pull":
            return (not self.a.no_pull), ("checks the manifest" if not self.a.no_pull else "--no-pull")
        if stage in ("preflight", "builds"):
            return True, "cheap, always run"
        if stage == "bosses":
            need = self.boss_pending()
            return bool(need), (f"boss rebuild unchecked for {sorted(need)}" if need else "every build in the pool has been checked")
        tok = self.token(stage)
        if tok is None:
            return True, "upstream has not run"
        rec = self.st.get(stage)
        if not rec:
            return True, "never ran"
        if rec["fp"] != tok:
            return True, "inputs changed"
        missing = [o for o in self.outputs(stage) if not os.path.exists(o)]
        if missing:
            return True, f"missing {missing[0]}"
        return False, "up to date"


# ------------------------------------------------------------------ stages
def st_pull(ctx):
    log = f"{P}/logs/{ctx.run_id}_pull.log"
    run(PY + ["scripts/pull_data.py"], log)
    return {}


def st_index(ctx):
    run(PY + ["scripts/make_split.py", "index", "--workers", str(ctx.a.workers)], f"{P}/logs/{ctx.run_id}_index.log")


def st_builds(ctx):
    r = bw.sync(ctx.a.finetune_from, ctx.a.min_epoch_runs)
    ctx._ff = r["finetune_from"]
    for f in r["flags"]:
        print("   FLAG", f)
    print(f"   finetune/test pool starts at {r['finetune_from']}")
    return {"finetune_from": r["finetune_from"]}


def st_bosses(ctx):
    """check the seed -> boss rebuild on builds that have not been checked (or have new rules to be tried), so labels are only made where it works"""
    need = ctx.boss_pending()
    names = sorted(need)
    seeds = f"{D}/bench/run_seeds_pending.csv.gz"
    run(PY + ["scripts/scan_seeds.py", "--builds", ",".join(names), "--out", seeds, "--workers", str(ctx.a.workers)], f"{P}/logs/{ctx.run_id}_bosses_scan.log")
    out = br.validate(seeds, names, verbose=False)
    for b, o in out.items():
        print(f"   {b}: valid_through {o['valid_through']} ({o['why']}), rules {o['rules']}")
    return {"checked": {b: o["valid_through"] for b, o in out.items()}}


def st_split(ctx):
    a = ctx.a
    run(PY + ["scripts/make_split.py", "split", "--finetune-from", ctx.finetune_from(), "--abandon-min-floor", str(a.abandon_min_floor), "--abandon-loss-floor", str(a.abandon_loss_floor), "--test-frac", str(a.test_frac)], f"{P}/logs/{ctx.run_id}_split.log")


def vkey(b):
    return tuple(int(x) for x in re.match(r"v(\d+)\.(\d+)\.(\d+)", b).groups())


def st_preflight(ctx):
    sp = split_info()
    sizes = sp.groupby("split").size().to_dict()
    print("   runs per split:", sizes)
    flags = json.load(open(f"{P}/build_flags.json"))["flags"] if os.path.exists(f"{P}/build_flags.json") else []
    warn = list(flags)
    pool = sp[sp["split"] != "pretrain"]
    for b, n in pool.groupby("build_id").size().items():
        vt = br.valid_through(b)
        if vt < 3:
            warn.append(f"{b}: {n} finetune/test runs, boss rebuild valid through act {vt}: the boss input is blank for the acts it does not cover")
    if sizes.get("test", 0) < 3000:
        warn.append(f"only {sizes.get('test', 0)} test runs: metric differences between models will be noise")
    for w in dict.fromkeys(warn):
        print("   WARNING:", w)
    return {"warnings": list(dict.fromkeys(warn)), "splits": sizes}


def st_snapshots(ctx):
    sp = split_info()
    done = ctx.st.get("snapshots", {}).get("jobs", {})
    new = {}
    for s, f, suf in SNAP_JOBS:
        k, fp = f"{s}{suf}", ctx.snap_fps[f"{s}{suf}"]
        out = f"{D}/snapshots/{k}.csv.gz"
        if done.get(k) == fp and os.path.exists(out) and "snapshots" not in ctx.a.force_stages and "all" not in ctx.a.force_stages:
            print(f"   {k}: unchanged, kept")
            new[k] = fp
            continue
        run(PY + ["scripts/make_snapshots.py", "--splits", s, "--floors-per-run", str(f), "--suffix", suf, "--workers", str(ctx.a.workers)], f"{P}/logs/{ctx.run_id}_snapshots_{k}.log")
        new[k] = fp
        ctx.st.setdefault("snapshots", {})["jobs"] = new
        save_state(ctx.st)   # a crash in a later job keeps the finished ones
    return {"jobs": new}


def st_vocab(ctx):
    run(PY + ["scripts/pretrain_finetune.py", "vocab"], f"{P}/logs/{ctx.run_id}_vocab.log")


def st_support(ctx):
    run(PY + ["scripts/copy_support.py"], f"{P}/logs/{ctx.run_id}_support.log")


def st_decisions(ctx):
    run(PY + ["scripts/extract_decisions.py", "--splits", "test", "--workers", str(ctx.a.workers)], f"{P}/logs/{ctx.run_id}_decisions.log")


def st_train(ctx):
    out = ctx.outputs("train")[0]
    run(PY + ["scripts/train_all.py", "--jobs", f"{ctx.a.features}:{ctx.a.seed}:{ctx.a.variant}", "--save-as", f"runs/{ctx.cand_name()}"], f"{P}/logs/{ctx.run_id}_train.log")
    return {"model": out}


METRIC_COLS = ["weighting", "head", "rows", "mean_y", "mean_p", "log_loss", "auc", "ece", "brier", "precision", "recall", "f1"]


def st_evaluate(ctx):
    a = ctx.a
    name, out = ctx.cand_name(), f"{M}/bench/pipeline_{ctx.cand_name()}"
    cand = f"runs/{name}"
    models = (["production/current"] if os.path.exists(f"{PROD}/current.pt") else []) + [cand]
    sections = {"full": "lift,picks,multipicks,upgrades,copies", "quick": "lift", "none": "lift"}[a.bench]
    run(PY + ["scripts/interaction_bench.py", "--models", ",".join(models), "--name", f"pipeline_{name}", "--sections", sections], f"{P}/logs/{ctx.run_id}_evaluate.log")
    if a.bench == "full":
        run(PY + ["scripts/extra_copy_audit.py", "--model", f"runs/{name}", "--bench", f"pipeline_{name}"], f"{P}/logs/{ctx.run_id}_audit.log")
    run(PY + ["scripts/enchant_effects.py", "--models", ",".join(models), "--name", f"pipeline_{name}"], f"{P}/logs/{ctx.run_id}_enchant_effects.log")   # n/a (and fast) when the candidate has no enchantment inputs
    d = pd.read_csv(f"{out}/lift_by_act.csv")
    d = d[d["subset"] == "all rows"].copy()
    d["model"] = d["model"].replace({"current": "production"})
    d["model"] = d["model"].where(d["model"] == "production", "candidate")
    d[["model"] + METRIC_COLS].to_csv(f"{out}/metrics.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.float_format", lambda v: f"{v:.4f}")
    print(d[d["weighting"] == "every_state"][["model"] + METRIC_COLS[1:]].sort_values(["head", "model"]).to_string(index=False))
    return {"bench": out, "candidate": name}


def mean_ll(d, model):
    g = d[(d["model"] == model) & (d["weighting"] == "every_state")]
    return float(g["log_loss"].mean())


def st_promote(ctx):
    a = ctx.a
    name = ctx.cand_name(); out = f"{M}/bench/pipeline_{name}"
    cand_pt = f"{M}/runs/{name}.pt"
    d = pd.read_csv(f"{out}/metrics.csv")
    has_prod = os.path.exists(f"{PROD}/current.pt")
    cand_ll = mean_ll(d, "candidate")
    if not has_prod:
        ok, why = True, "no production model yet"
    else:
        prod_ll = mean_ll(d, "production")
        ok = cand_ll <= prod_ll + a.tol
        why = f"mean every-state log loss over the 3 heads: candidate {cand_ll:.4f} vs production {prod_ll:.4f} (tolerance {a.tol})"
    ef = f"{out}/enchant_effects_summary.csv"
    if has_prod and os.path.exists(ef):   # enchantment-effect gate (enchant_effects.py): erratic effects of enchanting a card block a promotion
        import enchant_effects as ee
        ok_e, why_e = ee.gate(pd.read_csv(ef), f"runs/{name}", "production/current", a.ench_ratio)
        print(f"   {why_e}"); why += "; " + why_e; ok = ok and ok_e
    if a.promote == "never":
        ok, why = False, why + "; --promote never"
    elif a.promote == "always":
        ok, why = True, why + "; --promote always"
    print(f"   {'PROMOTE' if ok else 'KEEP PRODUCTION'}: {why}")
    if ok:
        os.makedirs(f"{PROD}/archive", exist_ok=True)
        if has_prod:
            old = json.load(open(f"{PROD}/current.json")) if os.path.exists(f"{PROD}/current.json") else {}
            tag = old.get("candidate") or time.strftime("%Y%m%d-%H%M%S")
            shutil.move(f"{PROD}/current.pt", f"{PROD}/archive/{tag}.pt")
            if os.path.exists(f"{PROD}/current.json"):
                shutil.move(f"{PROD}/current.json", f"{PROD}/archive/{tag}.json")
        shutil.copyfile(cand_pt, f"{PROD}/current.pt")   # a fresh mtime: the bench caches scores by model file name, size and mtime
        sp = split_info()
        meta = dict(candidate=name, run_id=ctx.run_id, promoted_at=time.strftime("%Y-%m-%d %H:%M:%S"), reason=why, features=a.features, variant=a.variant, seed=a.seed,
                    data=dict(runs=sp.groupby("split").size().to_dict(), builds=sorted(sp["build_id"].unique(), key=vkey), finetune_from=ctx.finetune_from(), test_frac=a.test_frac,
                              boss_rebuild={b: br.valid_through(b) for b in sorted(sp["build_id"].unique(), key=vkey)}, flags=json.load(open(f"{P}/build_flags.json")).get("flags", []) if os.path.exists(f"{P}/build_flags.json") else []),
                    fingerprints={s: ctx.st.get(s, {}).get("fp") for s in STAGES if s in ctx.st},
                    metrics=d[d["model"] == "candidate"].drop(columns="model").to_dict("records"))
        json.dump(meta, open(f"{PROD}/current.json", "w"), indent=1, default=str)
        import calibration   # Platt layer fitted on the validation runs, scored on the test runs; the UI reads current.calibration.json (calibration.py)
        cal_path = f"{PROD}/current.calibration.json"
        if has_prod and os.path.exists(cal_path):
            shutil.copyfile(cal_path, f"{PROD}/archive/{tag}.calibration.json")
        calibration.refresh(["production/current"], cal_path, log=lambda m: print(f"   {m}"))
    return {"promoted": ok, "reason": why}


RUNNERS = dict(pull=st_pull, index=st_index, builds=st_builds, bosses=st_bosses, split=st_split, preflight=st_preflight, snapshots=st_snapshots, vocab=st_vocab, support=st_support, decisions=st_decisions,
               train=st_train, evaluate=st_evaluate, promote=st_promote)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--status", action="store_true", help="show which stages are stale and why, run nothing")
    ap.add_argument("--no-pull", action="store_true", help="skip the download check (work with the files in data/raw)")
    ap.add_argument("--from", dest="from_", default=STAGES[0], choices=STAGES)
    ap.add_argument("--to", default=STAGES[-1], choices=STAGES)
    ap.add_argument("--only", default="", help="comma separated stages")
    ap.add_argument("--force", default="", help="comma separated stages to rerun even if up to date ('all' = every stage in range); downstream stages follow because their inputs change")
    ap.add_argument("--workers", type=int, default=8, help="processes for the passes over the raw runs")
    ap.add_argument("--finetune-from", default="auto", help="first build of the finetune/test pool, older builds are pretrain; auto = the newest build epoch with enough runs (build_watch.py)")
    ap.add_argument("--min-epoch-runs", type=int, default=40000, help="runs (that build onwards) a new build epoch needs before the finetune pool moves to it")
    ap.add_argument("--abandon-min-floor", type=int, default=0, help="abandoned runs shorter than this many map points are dropped (0 keeps all)")
    ap.add_argument("--abandon-loss-floor", type=float, default=float("inf"), help="abandons with at least this many map points count as losses, the rest are censored (default inf: every abandon is censored)")
    ap.add_argument("--test-frac", type=float, default=0.15)
    ap.add_argument("--features", default="V6", choices=["V5", "V6"], help="V6 = V5 + act boss one-hots")
    ap.add_argument("--variant", default="fliphard", choices=["base", "flip", "cap", "flipcap", "hard", "fliphard"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bench", default="full", choices=["full", "quick", "none"], help="full = lift, picks, multipicks, upgrades, copies and the extra-copy audit; quick/none = the metrics table only")
    ap.add_argument("--promote", default="auto", choices=["auto", "always", "never"])
    ap.add_argument("--ench-ratio", type=float, default=1.5, help="a candidate with enchantment inputs is not promoted if its near-worst single-row swing from enchanting one card is more than this many times production's (enchant_effects.py); 0 = off")
    ap.add_argument("--tol", type=float, default=0.002, help="a candidate is promoted if its mean every-state log loss is at most this much worse than production's")
    a = ap.parse_args()
    a.force_stages = [x for x in a.force.split(",") if x]
    ctx = Ctx(a)
    todo = [s for s in STAGES if STAGES.index(a.from_) <= STAGES.index(s) <= STAGES.index(a.to) and (not a.only or s in a.only.split(","))]
    for s in STAGES:   # fingerprints of the stages that are not run now come from the state
        ctx.tok[s] = ctx.st.get(s, {}).get("fp")
    t_all = time.time()
    print(f"sts2 pipeline {ctx.run_id}  stages: {', '.join(todo)}", flush=True)
    upstream_stale = False
    for s in todo:
        try:
            stale, why = (True, "an upstream stage is stale") if (a.status and upstream_stale and s != "preflight") else ctx.stale(s)
        except FileNotFoundError:
            stale, why = True, "upstream output missing"
        if a.status:
            print(f"  {s:10s} {'STALE ' if stale else 'ok    '} {why}")
            upstream_stale = upstream_stale or (stale and s not in ("pull", "preflight", "builds"))
            continue
        print(f"== {s}: {why}", flush=True)
        if not stale:
            ctx.tok[s] = ctx.token(s)
            continue
        t = time.time()
        res = RUNNERS[s](ctx) or {}
        tok = ctx.token(s) if s != "pull" else None
        if s != "pull":
            ctx.tok[s] = tok
        if tok is not None and s != "preflight":
            rec = ctx.st.get(s, {}); rec.update(fp=tok, finished=time.strftime("%Y-%m-%d %H:%M:%S"), seconds=round(time.time() - t), **res)
            ctx.st[s] = rec
            save_state(ctx.st)
        print(f"== {s}: done in {time.time() - t:.0f}s", flush=True)
    if not a.status:
        print(f"pipeline finished in {(time.time() - t_all) / 60:.1f} min. production: {ctx.prod_id()}")


if __name__ == "__main__":
    main()
