"""Where the run exports live, in one place (make_split.py, make_snapshots.py and everything that rereads runs go through here).

A source is a gzip JSONL file of runs. Its name is the basename, which is what data/splits/split.csv.gz stores in its `source` column.
  * every data/raw/runs-*.jsonl.gz and data/raw_*/runs-*.jsonl.gz (scripts/pull_data.py writes to data/raw)
  * the paged delta files of the 2026-11-13 pull (extra runs, deduplicated by run_hash later)
When two files share a name (the old and the re-downloaded runs-v0.111.0.jsonl.gz) the NEWEST one wins, so a fresh pull is picked up without deleting anything.
The list is ordered newest file first: that is the priority when the same run_hash is in several files.
"""
import glob, os

D = "data"
EXTRA = [f"{D}/delta_2026-11-07_to_11-13_new_only.jsonl.gz", f"{D}/missing_from_delta.jsonl.gz", f"{D}/delta_2026-11-13_to_11-26_new_only.jsonl.gz", f"{D}/delta_2026-11-13_to_12-04_new_only.jsonl.gz"]


def sources():
    """[(name, path)] newest file first, one entry per name"""
    cands = (glob.glob(f"{D}/raw/runs-*.jsonl.gz") + glob.glob(f"{D}/raw_*/runs-*.jsonl.gz") + [p for p in EXTRA if os.path.exists(p)]
             + glob.glob(f"{D}/delta_*_new_only.jsonl.gz"))   # since 2026-12-06 every deduplicated delta file (pull_delta.py output) is picked up without editing EXTRA
    best = {}
    for p in cands:
        n = os.path.basename(p)
        if n not in best or os.path.getmtime(p) > os.path.getmtime(best[n]):
            best[n] = p
    return sorted(best.items(), key=lambda kv: (-os.path.getmtime(kv[1]), kv[0]))


def source_paths():
    return dict(sources())


def signature():
    """(name, size, mtime) of every source: changes when a file is added or replaced"""
    return [(n, os.path.getsize(p), int(os.path.getmtime(p))) for n, p in sources()]
