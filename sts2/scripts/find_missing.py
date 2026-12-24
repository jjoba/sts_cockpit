"""Runs in NEWFILE whose run_hash is in neither RAWDIR/runs-*.jsonl.gz nor the delta pages. usage: find_missing.py NEWFILE RAWDIR DELTADIR OUT"""
import gzip, glob, re, sys
from multiprocessing import Pool
new, raw, delta, out = sys.argv[1:5]
pat = re.compile(r'"run_hash": ?"([0-9a-f]+)"')
def hashes(f):
    with gzip.open(f, "rt") as fh:
        return {m.group(1) for l in fh if (m := pat.search(l))}
if __name__ == "__main__":
    files = sorted(glob.glob(raw + "/runs-*.jsonl.gz")) + sorted(glob.glob(delta + "/page_*.jsonl.gz"))
    with Pool(6) as p: known = set().union(*p.map(hashes, files, chunksize=1))
    kept = total = 0
    with gzip.open(new, "rt") as fh, gzip.open(out, "wt") as o:
        for l in fh:
            total += 1
            m = pat.search(l)
            if m and m.group(1) not in known: o.write(l); kept += 1
    print("known", len(known), "| v0.111.0 runs", total, "| missing from raw+delta:", kept)
