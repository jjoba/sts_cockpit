"""One row per run with the seed and the boss labels the run logged: data/bench/run_seeds.csv.gz

  ../sts_cockpit_venv/bin/python -I scripts/scan_seeds.py [--workers 6]

Columns: run_hash, split, seed, character, ascension, build_id, start_time, win, abandoned, acts (the act themes, joined by |), n_acts, boss1, boss2, boss3 ('' when the
run never fought that boss: the game only logs a boss when it is fought), floors. Runs are the ones in data/splits/split.csv.gz.
"""
import argparse, csv, gzip, json, os, shutil, sys
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_snapshots as ms
from extract_decisions import logged_bosses as bosses

D = "data"
FIELDS = ["run_hash", "split", "seed", "character", "ascension", "build_id", "start_time", "win", "abandoned", "acts", "n_acts", "boss1", "boss2", "boss3", "floors"]


def work(args):
    path, info, w, n_workers, part = args
    n = 0
    with gzip.open(part, "wt", newline="") as fh:
        wr = csv.writer(fh)
        for i, line in enumerate(gzip.open(path, "rt")):
            if i % n_workers != w:
                continue
            m = ms.HASH.search(line)
            if not m or m.group(1) not in info:
                continue
            r = json.loads(line)
            b = bosses(r)
            wr.writerow([r["run_hash"], info[r["run_hash"]], r["seed"], r["players"][0]["character"], r["ascension"], r["build_id"], r["start_time"], int(bool(r["win"])),
                         int(bool(r["was_abandoned"])), "|".join(r["acts"]), len(r["map_point_history"])] + b + [sum(len(a) for a in r["map_point_history"])])
            n += 1
    print(f"{os.path.basename(path)} worker {w}: {n} runs", flush=True)
    return part


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--builds", default="", help="comma separated builds: only their runs (the pipeline checks new builds this way)")
    ap.add_argument("--out", default=f"{D}/bench/run_seeds.csv.gz")
    a = ap.parse_args()
    sp = pd.read_csv(f"{D}/splits/split.csv.gz")
    if a.builds:
        sp = sp[sp["build_id"].isin(a.builds.split(","))]
    os.makedirs(f"{D}/bench/_parts", exist_ok=True)
    jobs = []
    for src, g in sp.groupby("source"):
        info = dict(zip(g["run_hash"], g["split"]))
        n_w = a.workers if os.path.getsize(ms.SOURCE_PATHS[src]) > 3e8 else 1
        jobs += [(ms.SOURCE_PATHS[src], info, w, n_w, f"{D}/bench/_parts/seeds_{len(jobs) + w:03d}.csv.gz") for w in range(n_w)]
    jobs.sort(key=lambda j: -os.path.getsize(j[0]))
    with ProcessPoolExecutor(a.workers) as ex:
        parts = list(ex.map(work, jobs))
    with open(a.out, "wb") as fo:
        with gzip.open(fo, "wt", newline="") as fh:
            csv.writer(fh).writerow(FIELDS)
        for p in parts:
            with open(p, "rb") as fi:
                shutil.copyfileobj(fi, fo)
            os.remove(p)
    print("done")


if __name__ == "__main__":
    main()
