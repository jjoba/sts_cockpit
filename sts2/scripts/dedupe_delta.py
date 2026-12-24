"""Write delta runs whose run_hash is not in data/raw/*.jsonl.gz to OUT (gzip JSONL). usage: dedupe_delta.py RAWDIR DELTADIR OUT"""
import gzip, glob, json, re, sys
from multiprocessing import Pool
raw, delta, out = sys.argv[1:4]
pat = re.compile(r'"run_hash": ?"([0-9a-f]+)"')
def hashes(f):
    s = set()
    with gzip.open(f, "rt") as fh:
        for l in fh:
            m = pat.search(l)
            if m: s.add(m.group(1))
    return s
if __name__ == "__main__":
    with Pool(6) as p:
        known = set().union(*p.map(hashes, sorted(glob.glob(raw + "/runs-*.jsonl.gz")), chunksize=1))
    print("known raw hashes:", len(known), flush=True)
    kept = dropped = 0; seen = set()
    with gzip.open(out, "wt") as o:
        for f in sorted(glob.glob(delta + "/page_*.jsonl.gz")):
            for l in gzip.open(f, "rt"):
                h = json.loads(l)["run_hash"]
                if h in known or h in seen: dropped += 1
                else: seen.add(h); o.write(l); kept += 1
    print("kept", kept, "dropped (already in raw or duplicate)", dropped)
