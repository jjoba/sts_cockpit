"""DEPRECATED 2026-12-06: use scripts/pull_delta.py (download_delta2.py, 20,000 runs per page, persistent cooldown). This script asks for 1,000 runs per page and hit the API limit after about 116 pages.

Page the Spire Codex runs API for runs submitted in [start, end) and write them as gzip JSONL parts.

usage: download_delta.py OUTDIR START_ISO END_ISO [RESUME_CURSOR] [--budget N]

Rate-limit compliance (documented limit: 120 credits per hour, one page of 1000 runs = 1 credit):
- every response's x-ratelimit-remaining / x-ratelimit-reset headers are read; the script stops cleanly
  (with the exact resume command) once remaining <= RESERVE, instead of spending the last credits.
- a 429 is never retried in a loop: it stops and prints the resume command with retry-after.
- --budget N caps the pages fetched in one run (default 100, leaving headroom for other calls).
- no exploratory calls: the cursor and parameter names are fixed below.
Prefer the static per-patch files (/exports/runs-{version}.jsonl.gz, see download_runs.py) for anything large.
"""
import subprocess, sys, tempfile, time
from pathlib import Path
from urllib.parse import quote

BASE = "https://spire-codex.com/api/exports/runs"
RESERVE = 10          # credits always left unspent
PAUSE = 1.0           # seconds between pages

args = [a for a in sys.argv[1:] if not a.startswith("--budget")]
budget = 100
if "--budget" in sys.argv:
    budget = int(sys.argv[sys.argv.index("--budget") + 1]); args.remove(str(budget))
out = Path(args[0]); out.mkdir(parents=True, exist_ok=True)
start, end = args[1], args[2]
cursor = args[3] if len(args) > 3 else None
page = len(list(out.glob("page_*.jsonl.gz"))) if cursor else 0
total = fetched = 0

def resume_cmd(c):
    return f"python3 -I scripts/download_delta.py {out} {start} {end} {c}"

while fetched < budget:
    page += 1
    url = f"{BASE}?limit=1000&end={quote(end)}&" + (f"cursor={quote(cursor)}" if cursor else f"start={quote(start)}")
    dest = out / f"page_{page:04d}.jsonl.gz"
    with tempfile.NamedTemporaryFile("w+", suffix=".hdr") as hdr:
        code = subprocess.run(["curl", "-sS", "-o", str(dest), "-D", hdr.name, "-w", "%{http_code}", url],
                              capture_output=True, text=True).stdout.strip()
        hdr.seek(0)
        h = {k.strip().lower(): v.strip() for k, v in (l.split(":", 1) for l in hdr if ":" in l)}
    if code == "429":
        dest.unlink(missing_ok=True)
        sys.exit(f"rate limited (429), retry-after {h.get('retry-after', '?')} s. Resume with:\n{resume_cmd(cursor or '')}")
    if code != "200":
        dest.unlink(missing_ok=True)
        sys.exit(f"HTTP {code} on page {page}; resume with:\n{resume_cmd(cursor or '')}")
    fetched += 1
    n = int(subprocess.run(f"gunzip -c {dest} | wc -l", shell=True, capture_output=True, text=True).stdout)
    total += n
    remaining = int(h.get("x-ratelimit-remaining", "999"))
    print(f"page {page}: {n} runs (total {total}), credits remaining {remaining}", flush=True)
    nxt = h.get("x-next-cursor")
    if not nxt or n == 0:
        print("done"); break
    cursor = nxt
    if remaining <= RESERVE:
        reset = float(h.get("x-ratelimit-reset", "0")) - time.time()
        sys.exit(f"stopping with {remaining} credits left; limit resets in {max(reset, 0):.0f} s. Resume with:\n{resume_cmd(cursor)}")
    time.sleep(PAUSE)
else:
    print(f"page budget {budget} reached. Resume with:\n{resume_cmd(cursor)}")
