"""Merge the catch-up delta pages into one deduplicated file, comparing against everything already held.

usage: dedupe_delta2.py OUT PAGEDIR [PAGEDIR ...]

Known hashes (read only): data/raw/runs-*.jsonl.gz, data/raw_*/runs-*.jsonl.gz, data/delta_2026-11-07_to_11-13_new_only.jsonl.gz,
data/missing_from_delta.jsonl.gz. The PAGEDIRs (in the order given) are the new pages; a run is written to OUT only if its
run_hash is not known and not already written. OUT must not exist. Nothing else is modified.
"""
import glob, gzip, json, os, re, sys
from multiprocessing import Pool

pat = re.compile(r'"run_hash": ?"([0-9a-f]+)"')


def hashes(f):
    s = set()
    with gzip.open(f, "rt") as fh:
        for l in fh:
            m = pat.search(l)
            if m:
                s.add(m.group(1))
    return s


if __name__ == "__main__":
    out, dirs = sys.argv[1], sys.argv[2:]
    if os.path.exists(out):
        sys.exit(f"{out} exists")
    known_files = sorted(glob.glob("data/raw/runs-*.jsonl.gz") + glob.glob("data/raw_*/runs-*.jsonl.gz")
                         + [f for f in glob.glob("data/delta_*_new_only.jsonl.gz") if os.path.abspath(f) != os.path.abspath(out)] + glob.glob("data/missing_from_delta.jsonl.gz")
                         + glob.glob("data/delta_2026-11-13_to_11-26/page_*.jsonl.gz"))   # every earlier deduplicated delta file (2026-12-06)
    with Pool(6) as p:
        known = set().union(*p.map(hashes, known_files, chunksize=1))
    print("known hashes:", len(known), "from", len(known_files), "files", flush=True)
    seen, kept, dropped, nohash = set(), 0, 0, 0
    tmp = out + ".part"
    with gzip.open(tmp, "wt") as o:
        for d in dirs:
            for f in sorted(glob.glob(d + "/page_*.jsonl.gz")):
                for l in gzip.open(f, "rt"):
                    m = pat.search(l)
                    if not m:
                        nohash += 1; o.write(l); kept += 1; continue
                    h = m.group(1)
                    if h in known or h in seen:
                        dropped += 1
                    else:
                        seen.add(h); o.write(l); kept += 1
    os.replace(tmp, out)
    print(f"kept {kept} (of which without run_hash {nohash}), dropped {dropped} (known or repeated)")
