"""Potion sidecar for every run in data/splits/split.csv.gz (V10 inputs; no snapshot rebuild needed).

  python -I scripts/extract_potions.py [--workers 10]  ->  data/snapshots/potions.csv.gz   columns: run_hash, ev, amb
    ev  = FLOOR~+ID or FLOOR~-ID (a potion picked or bought, or used or discarded, on that floor) joined by |, in replay order; runs with no potion events are absent
    amb = first floor with an inconsistent event (potion_util.potion_events), empty if none
  data/snapshots/potion_vocab.json = potion ids with at least MIN_PICKS pickups in the split runs, most common first (the rest share one 'other' column)

Events come from potion_util.potion_events; a row at floor f holds the events of floors < f and is masked 'unknown' when amb is set and f > amb.
"""
import argparse, collections, csv, gzip, json, os, re, shutil, sys
from concurrent.futures import ProcessPoolExecutor
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from potion_util import potion_events
from sources import source_paths

D = "data"
MIN_PICKS = 300
HASH = re.compile(r'"run_hash"\s*:\s*"([0-9a-f]+)"')


def work(args):
    path, hashes, w, n_workers, part = args
    n = 0; cnt = collections.Counter()
    with gzip.open(part, "wt", newline="") as fh:
        wr = csv.writer(fh)
        for i, line in enumerate(gzip.open(path, "rt")):
            if i % n_workers != w or '"potion' not in line:
                continue
            m = HASH.search(line)
            if not m or m.group(1) not in hashes:
                continue
            r = json.loads(line)
            if len(r["players"]) != 1:
                continue
            ev, amb = potion_events(r)
            if ev:
                wr.writerow([m.group(1), "|".join(f"{f}~{'+' if s > 0 else '-'}{pid}" for f, s, pid in ev), "" if amb is None else amb]); n += 1
                cnt.update(pid for f, s, pid in ev if s > 0)
    print(f"{os.path.basename(path)} worker {w}: {n} runs", flush=True)
    return part, cnt


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=10); a = ap.parse_args()
    P = source_paths(); sp = pd.read_csv(f"{D}/splits/split.csv.gz", usecols=["run_hash", "source"])
    os.makedirs(f"{D}/snapshots/_parts", exist_ok=True)
    jobs = []
    for src, g in sp.groupby("source"):
        hs = set(g["run_hash"]); nw = a.workers if os.path.getsize(P[src]) > 3e8 else 1
        jobs += [(P[src], hs, w, nw, f"{D}/snapshots/_parts/pot_{len(jobs) + w:03d}.csv.gz") for w in range(nw)]
    jobs.sort(key=lambda j: -os.path.getsize(j[0]))
    with ProcessPoolExecutor(a.workers) as ex:
        parts = list(ex.map(work, jobs))
    out = f"{D}/snapshots/potions.csv.gz"
    tot = collections.Counter()
    with open(out, "wb") as fo:
        with gzip.open(fo, "wt", newline="") as fh:
            csv.writer(fh).writerow(["run_hash", "ev", "amb"])
        for part, cnt in parts:
            tot.update(cnt)
            with open(part, "rb") as fi:
                shutil.copyfileobj(fi, fo)
            os.remove(part)
    vocab = [k for k, v in tot.most_common() if v >= MIN_PICKS and "-" not in k]   # ids with '-' are mod content
    json.dump(vocab, open(f"{D}/snapshots/potion_vocab.json", "w"))
    print("wrote", out, "vocab", len(vocab), "of", len(tot), "ids", flush=True)


if __name__ == "__main__":
    main()
