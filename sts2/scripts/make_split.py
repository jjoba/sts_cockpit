"""Pretrain / finetune / test split of the Spire Codex runs, solo standard runs only.

Two stages, so the abandon cutoff and test share can be changed without rereading 12 GB of runs:

  python -I scripts/make_split.py index              # slow (minutes): one light row per run -> data/index/runs_index.csv.gz
  python -I scripts/make_split.py split [options]    # fast: reads the index, writes data/splits/

Rules
  * Eligible: one player, one of the base characters (the five originals plus FOOL from v0.113.0; modded characters dropped, --characters), game_mode standard, no modifiers, release build (vMAJOR.MINOR.PATCH; rc and NON-RELEASE-VERSION builds are dropped).
  * Runs that mention modded content (a CARD. or RELIC. id with a '-') are dropped, whichever build they are from.
  * Runs with edited or impossible values are dropped too (added 2026-12-01): more than MAX_FLOORS map points, a max HP above MAX_HP_PEAK, or gold above MAX_GOLD_PEAK at any point of the run.
    A standard solo run is 48 map points, +1 at ascension 10+, +2 with the Golden Compass, so 51 at most; 99.9% of runs are at 51 or fewer. Runs above it (up to 200 floors, 99,999 max HP, 200M gold) passed
    the id filter, were mostly wins and are under 0.1% of rows. TO-DO when ACT 4 IS RELEASED: raise MAX_FLOORS here (an act 4 adds its own floors) together with set_net.N_FLOORS and compare_v1_v5.MAX_FLOOR (both 56).
  * Runs are deduplicated by run_hash. Sources and their priority (newest file first) come from scripts/sources.py. The index is cached per source file (data/index/parts), so a new pull only rereads the new or replaced files.
  * Builds below --finetune-from (default v0.111.0) are pretrain. Builds at or above it are the finetune/test pool.
  * Abandoned runs: kept in pretrain and finetune, never in test. By default every abandon is CENSORED (column censored = 1): it is an unfinished run, so make_snapshots.py gives it
    -1 (no answer) on every milestone it did not reach, and 1 on the ones it did. --abandon-loss-floor F makes abandons that reached floor F or later real losses instead (censored = 0),
    --abandon-min-floor N drops abandons shorter than N map points altogether (default 0 = keep all). The old rule is --abandon-min-floor 5 --abandon-loss-floor 5.
  * Finetune/test (--test-by build, the default since 2026-12-04): blocked by build, then by start_time. Inside each build of the pool the newest --test-frac (default 0.15) of its kept, non-abandoned runs is test, everything earlier in that build is finetune. --test-by time is the old single time cut over the pool.
  * label = 1 for a win, 0 otherwise; a censored abandon has censored = 1 and its label is not to be learned from.
Output rows carry run_hash, source file, build, start_time, character, ascension, win, abandoned, floors, split, label (no deck data, join back to the raw files by run_hash).
"""
import argparse, glob, gzip, json, os, re, sys
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sources as src

D = "data"
VERSION = re.compile(r"^v(\d+)\.(\d+)\.(\d+)$")
INDEX = f"{D}/index/runs_index.csv.gz"
PARTS = f"{D}/index/parts"   # one cached index per source file, keyed by name, size and mtime: only new or replaced files are reread
import mod_ids
MOD_HYPHEN = re.compile(r'"(?:CARD|RELIC)\.[A-Z0-9_]*-')   # modded content: an id with a '-' (vanilla ids never have one)


class _Mod:   # 2026-12-11: also the named mod / test ids of mod_ids.py (ids without a hyphen that the old rule missed)
    @staticmethod
    def search(line):
        return MOD_HYPHEN.search(line) or mod_ids.LINE.search(line)


MOD = _Mod()
INF = float("inf")
COLS = ["run_hash", "source", "build_id", "start_time", "character", "ascension", "win", "abandoned", "floors", "modded", "max_hp_peak", "gold_peak", "act_odd", "game_mode"]
MODES = ("standard", "dread")   # 2026-12-23 (user): Dread runs join the data with their own input flag (compare_v1_v5 V13); daily, blitz and custom stay out
MAX_FLOORS = 51      # 48 map points, +1 at ascension 10+, +2 with the Golden Compass. RAISE when act 4 is released (see the Rules above)
MAX_HP_PEAK = 250    # the STS1 rule (outstanding_experiments.md, "Modded runs"): edited values of 99,999 max HP and millions of gold
MAX_GOLD_PEAK = 3000
INDEX_VERSION = "v5"   # v5: Dread runs and the game_mode column (2026-12-23)   # part caches from before the act_odd column are reread (v2: peak columns)


ACT_LEN_OK = ({17}, {16, 18}, {15, 16})   # map points per act the game can produce: act 1 17, act 2 16 (18 with the Golden Compass), act 3 15 (16 with the second boss from A10); the ascension and compass splits are NOT enforced (rare legitimate exceptions)


def act_odd(r):
    """1 when a finished act has a length the vanilla game cannot produce, or the run has more than three acts (edited or modded maps that the card/relic id filter misses; found 2026-12-06: v0.105.1 act 1 of 18-19 points in 1.5% of runs, v0.106.1 act 3 of 18 in 0.7%).
    An act counts as finished when a later act exists, or for the last act when the run is a win (same rule as check_build.py). TO-DO when ACT 4 IS RELEASED: allow a fourth act here (with MAX_FLOORS)."""
    lens = [len(a) for a in r["map_point_history"]]
    if len(lens) > len(ACT_LEN_OK):
        return 1
    for i, n in enumerate(lens):
        if (i < len(lens) - 1 or r["win"]) and n not in ACT_LEN_OK[i]:
            return 1
    return 0


def index_file(args):
    name, path = args
    part = f"{PARTS}/{name}.{INDEX_VERSION}.{os.path.getsize(path)}.{int(os.path.getmtime(path))}.csv.gz"
    ids_file = part.replace(".csv.gz", ".ids.json")
    if os.path.exists(part) and os.path.exists(ids_file):
        print(f"cached {name}", flush=True)
        return name, pd.read_csv(part), json.load(open(ids_file))
    rows, ids = [], {}
    for line in gzip.open(path, "rt"):
        modded = bool(MOD.search(line))
        r = json.loads(line)
        if len(r["players"]) != 1 or r["game_mode"] not in MODES or r["modifiers"]:
            continue
        m = VERSION.match(r["build_id"] or "")
        if not m:
            continue
        if not modded:   # per build, in how many runs each card / relic id appears: the pipeline spots new content from this (build_watch.py)
            e = ids.setdefault(r["build_id"], {"cards": {}, "relics": {}})
            for k, items in (("cards", r["players"][0]["deck"]), ("relics", r["players"][0]["relics"])):
                for i in {x["id"] for x in items}:
                    e[k][i] = e[k].get(i, 0) + 1
        stats = [pt["player_stats"][0] for a in r["map_point_history"] for pt in a if pt.get("player_stats")]
        hp_peak, gold_peak = max([s_.get("max_hp", 0) for s_ in stats], default=0), max([s_.get("current_gold", 0) for s_ in stats], default=0)
        rows.append((r["run_hash"], name, r["build_id"], int(r["start_time"]), r["players"][0]["character"], r["ascension"],
                     int(bool(r["win"])), int(bool(r["was_abandoned"])), sum(len(a) for a in r["map_point_history"]), int(modded), hp_peak, gold_peak, act_odd(r), r["game_mode"]))
    df = pd.DataFrame(rows, columns=COLS)
    os.makedirs(PARTS, exist_ok=True)
    json.dump(ids, open(ids_file, "w"))
    df.to_csv(part + ".tmp", index=False, compression="gzip"); os.replace(part + ".tmp", part)
    for old in glob.glob(f"{PARTS}/{name}.*"):   # an earlier version of this file
        if not old.startswith(part[:-len(".csv.gz")]):
            os.remove(old)
    print(f"indexed {path}: {len(df)} eligible runs", flush=True)
    return name, df, ids


def build_index(workers):
    os.makedirs(os.path.dirname(INDEX), exist_ok=True)
    files = src.sources()   # newest file first = priority when a run_hash is in several files
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(index_file, sorted(files, key=lambda f: -os.path.getsize(f[1]))))
    parts = {n: d for n, d, _ in res}
    content = {}
    for _, _, ids in res:
        for b, e in ids.items():
            c = content.setdefault(b, {"cards": {}, "relics": {}})
            for k in ("cards", "relics"):
                for i, n in e[k].items():
                    c[k][i] = c[k].get(i, 0) + n
    json.dump(content, open(f"{D}/index/build_content.json", "w"))
    df = pd.concat([parts[n] for n, _ in files], ignore_index=True)
    n = len(df)
    df = df.drop_duplicates("run_hash")   # concat order is the priority order
    print(f"{n} eligible rows, {len(df)} after dedupe by run_hash, {int(df['modded'].sum())} modded", flush=True)
    df.to_csv(INDEX, index=False)


def version_key(b):
    return tuple(int(x) for x in VERSION.match(b).groups())


def split(a):
    df = pd.read_csv(INDEX)
    if "game_mode" in df:   # the legacy split stays standard-only
        df = df[df["game_mode"] == "standard"]
    n_mod = int(df["modded"].sum())
    df = df[df["modded"] == 0].drop(columns="modded")   # runs that touch modded cards or relics change the game's balance and are left out everywhere
    print(f"dropped {n_mod} modded runs")
    odd = (df["floors"] > MAX_FLOORS) | (df["max_hp_peak"] > MAX_HP_PEAK) | (df["gold_peak"] > MAX_GOLD_PEAK)
    print(f"dropped {int(odd.sum())} runs with edited or impossible values (floors > {MAX_FLOORS}: {int((df['floors'] > MAX_FLOORS).sum())}, max HP > {MAX_HP_PEAK}: {int((df['max_hp_peak'] > MAX_HP_PEAK).sum())}, gold > {MAX_GOLD_PEAK}: {int((df['gold_peak'] > MAX_GOLD_PEAK).sum())}; they overlap)")
    df = df[~odd].drop(columns=["max_hp_peak", "gold_peak"])
    odd_act = df["act_odd"] == 1   # impossible act lengths (2026-12-06), every build
    print(f"dropped {int(odd_act.sum())} runs with act lengths the game cannot produce; by build (top): {df[odd_act]['build_id'].value_counts().head(8).to_dict()}")
    df = df[~odd_act].drop(columns="act_odd")
    floor_from = version_key(a.finetune_from)
    before = len(df)
    df = df[df["character"].isin(["CHARACTER." + c.upper() for c in a.characters.split(",")])]
    print(f"character filter {a.characters}: kept {len(df)} of {before} indexed runs")
    df["vkey"] = df["build_id"].map(version_key)
    df["is_pool"] = df["vkey"] >= floor_from
    # abandon rule: shorter than --abandon-min-floor is dropped; the rest are censored unless they reached --abandon-loss-floor (then a loss)
    df = df[(df["abandoned"] == 0) | (df["floors"] >= a.abandon_min_floor)].copy()
    df["censored"] = ((df["abandoned"] == 1) & (df["floors"] < a.abandon_loss_floor)).astype(int)
    df["label"] = df["win"]
    df["split"] = "pretrain"
    pool = df[df["is_pool"]]
    cand = pool[pool["abandoned"] == 0]  # test never holds an abandon, so the time cut is taken over runs that can be in it
    df.loc[df["is_pool"], "split"] = "finetune"
    if a.test_by == "build":
        # blocked by build, then by date (2026-12-04): inside every build of the pool the newest --test-frac of its non-abandoned runs is test, so every build is in finetune and in test
        # and the live patch is trained on; finetune of a build stays strictly earlier than that build's test
        cuts = cand.groupby("build_id")["start_time"].quantile(1 - a.test_frac)
        cutr = df["build_id"].map(cuts)
    else:
        cut = cand["start_time"].quantile(1 - a.test_frac); cuts = {"all": cut}
        cutr = pd.Series(cut, index=df.index)
    late = df["is_pool"] & (df["start_time"] > cutr)
    df.loc[late & (df["abandoned"] == 0), "split"] = "test"
    # abandons later than the cut are not test, and finetune must stay strictly earlier than test
    df = df[~((df["split"] == "finetune") & (df["start_time"] > cutr.loc[df.index]))]
    cut = min(dict(cuts).values())
    out = f"{D}/splits"
    os.makedirs(out, exist_ok=True)
    df.drop(columns=["vkey", "is_pool"]).to_csv(f"{out}/split.csv.gz", index=False)
    meta = {"finetune_from": a.finetune_from, "abandon_min_floor": a.abandon_min_floor, "abandon_loss_floor": None if a.abandon_loss_floor == INF else a.abandon_loss_floor, "test_frac": a.test_frac, "characters": a.characters, "test_by": a.test_by, "test_cut_start_time": {k: int(v) for k, v in dict(cuts).items()}}
    json.dump(meta, open(f"{out}/split_params.json", "w"), indent=1)
    t = pd.to_datetime(cut, unit="s")
    print(f"params {meta}  (cut = {t})")
    for s in ["pretrain", "finetune", "test"]:
        g = df[df["split"] == s]
        print(f"{s:9s} n={len(g):8d} win={g['win'].mean():.3f} abandoned_kept={int(g['abandoned'].sum()):6d} censored={int(g['censored'].sum()):6d} "
              f"start {pd.to_datetime(g['start_time'].min(), unit='s').date()} to {pd.to_datetime(g['start_time'].max(), unit='s').date()}  "
              f"builds={g['build_id'].nunique()}")
    print(df[df["split"] != "pretrain"].groupby(["build_id", "split"]).size().to_string())


def split12(a):
    """V12 split (2026-12-06, user): ONE structure, train / val / test = 80 / 10 / 10 by run (all floors of a run on one side), stratified by build x ascension x character, no time ordering, no pretrain/finetune.
    Same run filters as split() (modded, edited values, impossible act lengths, characters, abandons shorter than --abandon-min-floor dropped), abandoned runs are in every part (censored, scored on the milestones they
    reached).
    Stable assignment (2026-12-19 fix): a run already in --keep-from (default the current data/splits/split.csv.gz, read before it is overwritten) keeps its part, so models trained on the old split are scored on runs
    they never saw. A run not in it gets u = blake2b(seed:run_hash) mapped to [0, 1) and goes to train if u < train_frac, val if u < train_frac + val_frac, else test, so its part depends on nothing but its
    own hash. Before this fix the key was one rng draw per row of the sorted run list, then a rank within each stratum: every refresh shifted the draws and reshuffled about 77% of runs between parts
    (12-11 and 12-18 refreshes). --fresh ignores --keep-from and assigns every run by its hash."""
    import hashlib
    import numpy as np
    prev = None
    if not a.fresh:
        if os.path.exists(a.keep_from):
            prev = pd.read_csv(a.keep_from, usecols=["run_hash", "split"]).set_index("run_hash")["split"]
            print(f"keeping the part of {len(prev)} runs from {a.keep_from}")
        else:
            sys.exit(f"--keep-from {a.keep_from} not found: pass --fresh to assign every run by its hash")
    df = pd.read_csv(INDEX)
    print("game modes in the index:", df["game_mode"].value_counts().to_dict())
    print(f"dropped {int(df['modded'].sum())} modded runs")
    df = df[df["modded"] == 0].drop(columns="modded")
    odd = (df["floors"] > MAX_FLOORS) | (df["max_hp_peak"] > MAX_HP_PEAK) | (df["gold_peak"] > MAX_GOLD_PEAK)
    print(f"dropped {int(odd.sum())} runs with edited or impossible values")
    df = df[~odd].drop(columns=["max_hp_peak", "gold_peak"])
    odd_act = df["act_odd"] == 1
    print(f"dropped {int(odd_act.sum())} runs with act lengths the game cannot produce")
    df = df[~odd_act].drop(columns="act_odd")
    before = len(df)
    df = df[df["character"].isin(["CHARACTER." + c.upper() for c in a.characters.split(",")])]
    print(f"character filter {a.characters}: kept {len(df)} of {before} indexed runs")
    df = df[(df["abandoned"] == 0) | (df["floors"] >= a.abandon_min_floor)].copy()
    df["censored"] = ((df["abandoned"] == 1) & (df["floors"] < a.abandon_loss_floor)).astype(int)
    df["label"] = df["win"]
    df = df.sort_values("run_hash").reset_index(drop=True)
    u = np.array([int.from_bytes(hashlib.blake2b(f"{a.seed}:{h}".encode(), digest_size=8).digest(), "big") / 2.0 ** 64 for h in df["run_hash"].astype(str)])
    df["split"] = np.where(u < a.train_frac, "train", np.where(u < a.train_frac + a.val_frac, "val", "test"))
    if prev is not None:
        old = df["run_hash"].map(prev)
        df["split"] = old.fillna(df["split"]).values
        print(f"parts kept from --keep-from: {int(old.notna().sum())}; new runs assigned by hash: {int(old.isna().sum())}")
    out = f"{D}/splits"; os.makedirs(out, exist_ok=True)
    df.to_csv(f"{out}/split.csv.gz", index=False)
    json.dump(dict(version="v12", train_frac=a.train_frac, val_frac=a.val_frac, seed=a.seed, assignment="sticky: runs in keep_from keep their part; new runs by blake2b(seed:run_hash) threshold (2026-12-19)", keep_from=None if a.fresh else a.keep_from, abandon_min_floor=a.abandon_min_floor,
                   abandon_loss_floor=None if a.abandon_loss_floor == INF else a.abandon_loss_floor, characters=a.characters), open(f"{out}/split_params.json", "w"), indent=1)
    for s_ in ["train", "val", "test"]:
        g_ = df[df["split"] == s_]
        print(f"{s_:6s} n={len(g_):8d} win={g_['win'].mean():.3f} abandoned={int(g_['abandoned'].sum()):6d} censored={int(g_['censored'].sum()):6d} builds={g_['build_id'].nunique()} dread={int((g_['game_mode'] == 'dread').sum())}")
    live = df[df["build_id"].isin(["v0.111.1", "v0.113.0", "v0.113.1", "v0.114.0"])]
    print("live builds, runs per part:\n" + live.groupby(["build_id", "split"]).size().unstack().to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("index"); i.add_argument("--workers", type=int, default=6)
    s = sub.add_parser("split")
    s.add_argument("--finetune-from", default="v0.111.0", help="first build of the finetune/test pool (inclusive); older builds are pretrain")
    s.add_argument("--abandon-min-floor", type=int, default=0, help="abandoned runs with fewer map points than this are dropped (default 0 keeps all)")
    s.add_argument("--abandon-loss-floor", type=float, default=INF, help="abandoned runs with at least this many map points count as losses, the rest are censored (default: every abandon is censored)")
    s.add_argument("--characters", default="ironclad,silent,defect,regent,necrobinder,fool", help="base-game characters kept (modded characters are dropped); FOOL joined 2026-12-04 (v0.113.0)")
    s.add_argument("--test-by", default="build", choices=["build", "time"], help="build: the newest --test-frac of each build of the pool is test (blocked by build, then date); time: one cut over the whole pool (the 2026-11-14 to 12-01 rule)")
    s.add_argument("--test-frac", type=float, default=0.15, help="newest share (by start_time) of the pool's non-abandoned runs that is test")
    t = sub.add_parser("split12")
    t.add_argument("--train-frac", type=float, default=0.8); t.add_argument("--val-frac", type=float, default=0.1); t.add_argument("--seed", type=int, default=12)
    t.add_argument("--abandon-min-floor", type=int, default=5); t.add_argument("--abandon-loss-floor", type=float, default=INF)
    t.add_argument("--characters", default="ironclad,silent,defect,regent,necrobinder,fool")
    t.add_argument("--keep-from", default=f"{D}/splits/split.csv.gz", help="previous split: its runs keep their part (default the current split file)")
    t.add_argument("--fresh", action="store_true", help="ignore --keep-from; assign every run by its hash")
    a = p.parse_args()
    build_index(a.workers) if a.cmd == "index" else split12(a) if a.cmd == "split12" else split(a)
