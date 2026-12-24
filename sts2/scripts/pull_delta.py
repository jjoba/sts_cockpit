"""STANDARD way to bring the sts2 data up to date while the static exports are down (2026-11-29 on): one command does the whole catch-up walk.

  ../sts_cockpit_venv/bin/python -I scripts/pull_delta.py [--end 2026-12-06T14:00:00Z] [--dry-run]

Uses download_delta2.py, i.e. BIG pages of 20,000 runs (the 12-04 walks pulled 560k runs in 29 pages without a 429; the old 1,000-run pages hit the limit after about 116 pages, i.e. 116k runs).
Steps: (1) start = the end of the latest finished walk (data/delta_walk*.json), end = now minus 10 minutes (or --end); (2) init + walk (stops for good at the first 429, state keeps blocked_until);
(3) dedupe_delta2.py against everything held -> data/delta_<start>_to_<end>_new_only.jsonl.gz, which sources.py picks up by name. Run `pipeline.py --from index` afterwards.
Never run a second walk while data/delta_walk*.json shows blocked_until in the future."""
import argparse, glob, json, os, subprocess, sys
from datetime import datetime, timezone, timedelta

PY = sys.executable
ap = argparse.ArgumentParser(); ap.add_argument("--end"); ap.add_argument("--dry-run", action="store_true"); a = ap.parse_args()
walks = []
for f in sorted(glob.glob("data/delta_walk*.json")):
    s = json.load(open(f))
    if s.get("blocked_until") and datetime.fromisoformat(s["blocked_until"]) > datetime.now(timezone.utc):
        sys.exit(f"{f} is blocked until {s['blocked_until']}: do not call the API before that")
    if s.get("done"):
        walks.append((s["end"], f))
if not walks:
    sys.exit("no finished walk state found (data/delta_walk*.json): start the first walk by hand with download_delta2.py --init")
start = max(walks)[0]
end = a.end or (datetime.now(timezone.utc) - timedelta(minutes=10)).strftime("%Y-%m-%dT%H:%M:%SZ")
tag = f"{start[:10]}_to_{end[5:10]}"; out = f"data/delta_{tag}"; state = f"data/delta_walk_{tag}.json"; new_only = f"data/delta_{tag}_new_only.jsonl.gz"
print(f"walk {start} -> {end} into {out}")
if a.dry_run:
    sys.exit(0)
if os.path.exists(new_only):
    sys.exit(f"{new_only} exists")
subprocess.run([PY, "-I", "scripts/download_delta2.py", "--init", state, out, start, end], check=True)
subprocess.run([PY, "-I", "scripts/download_delta2.py", state], check=True)
s = json.load(open(state))
if not s.get("done"):
    sys.exit(f"walk not finished ({s.get('runs')} runs, blocked_until {s.get('blocked_until')}); rerun later from the state file")
subprocess.run([PY, "-I", "scripts/dedupe_delta2.py", new_only, out], check=True)
print("done:", new_only)
