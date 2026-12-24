"""Enchantment sidecar for every run in data/splits/split.csv.gz (no snapshot rebuild needed).

  python -I scripts/extract_enchant.py [--workers 10]  ->  data/snapshots/enchant2.csv.gz   columns: run_hash, ench   (ench = CARD~ENCHANTMENT~from_floor~amount joined by |; runs with none are absent; enchant.csv.gz, the V8 file, has no amount)

Entries come from enchant_util.enchant_entries; a row at floor f holds the ones with from_floor < f. Lines with no 'enchantment' text are skipped without parsing, so this is mostly a decompress pass.
"""
import argparse, csv, gzip, json, os, re, sys
from concurrent.futures import ProcessPoolExecutor
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from enchant_util import enchant_entries
from sources import source_paths

D = "data"
HASH = re.compile(r'"run_hash"\s*:\s*"([0-9a-f]+)"')


def work(args):
    path, hashes, w, n_workers, part = args
    n = 0
    with gzip.open(part, "wt", newline="") as fh:
        wr = csv.writer(fh)
        for i, line in enumerate(gzip.open(path, "rt")):
            if i % n_workers != w or '"enchantment"' not in line:
                continue
            m = HASH.search(line)
            if not m or m.group(1) not in hashes:
                continue
            r = json.loads(line)
            if len(r["players"]) != 1:
                continue
            ent = enchant_entries(r, amounts=True)
            if ent:
                wr.writerow([m.group(1), "|".join(f"{c}~{e}~{f}~{a}" for c, e, f, a in ent)]); n += 1
    print(f"{os.path.basename(path)} worker {w}: {n} runs", flush=True)
    return part


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=10); a = ap.parse_args()
    P = source_paths(); sp = pd.read_csv(f"{D}/splits/split.csv.gz", usecols=["run_hash", "source"])
    os.makedirs(f"{D}/snapshots/_parts", exist_ok=True)
    jobs = []
    for src, g in sp.groupby("source"):
        hs = set(g["run_hash"]); nw = a.workers if os.path.getsize(P[src]) > 3e8 else 1
        jobs += [(P[src], hs, w, nw, f"{D}/snapshots/_parts/ench_{len(jobs) + w:03d}.csv.gz") for w in range(nw)]
    jobs.sort(key=lambda j: -os.path.getsize(j[0]))
    with ProcessPoolExecutor(a.workers) as ex:
        parts = list(ex.map(work, jobs))
    out = f"{D}/snapshots/enchant2.csv.gz"   # same entries as enchant.csv.gz (V8) plus the amount as a fourth field; V9 reads this one
    with open(out, "wb") as fo:
        with gzip.open(fo, "wt", newline="") as fh:
            csv.writer(fh).writerow(["run_hash", "ench"])
        for part in parts:
            with open(part, "rb") as fi:
                import shutil; shutil.copyfileobj(fi, fo)
            os.remove(part)
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
