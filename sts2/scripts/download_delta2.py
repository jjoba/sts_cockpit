"""Gentle, resumable pull of the Spire Codex runs API in big pages, for when the static exports are down.

usage: download_delta2.py STATE.json   (state file is created by --init, see below)
       download_delta2.py --init STATE.json OUTDIR START END [CURSOR] [--first-page N]

Design (2026-12-04): the API's x-ratelimit headers are absent or wrong (999), and the real limit hit twice at about
116 pages of 1000 runs after which a 429 came with retry-after about 85,000 s. Whether it counts requests or runs is unknown,
so this walks at 20,000 runs per page (about 65 s each), pauses between pages, and stops at the first 429 for good:
the state file records `blocked_until`, and the script refuses to call the API before that time.
- 429: write blocked_until = now + retry-after (default 24 h + margin), stop, never retry.
- 503: honour Retry-After once or twice, then stop (state keeps the cursor).
- any other non-200: stop.
- Each page is written to a .part file, checked with gzip -t, and moved into place; the cursor in the state file only advances after that.
- The cursor does not embed the window, so START and END stay fixed for one walk; walks are separate state files.
Only writes under OUTDIR (a new folder); never touches data/raw.
"""
import json, os, subprocess, sys, time, tempfile
from datetime import datetime, timezone, timedelta
from pathlib import Path
from urllib.parse import quote

BASE = "https://spire-codex.com/api/exports/runs"
LIMIT = 20000
PAUSE = 20.0          # seconds between pages
MAX_503 = 2


def now():
    return datetime.now(timezone.utc)


def save(state, path):
    tmp = str(path) + ".tmp"
    json.dump(state, open(tmp, "w"), indent=1)
    os.replace(tmp, path)


def init(argv):
    pos = [a for a in argv if not a.startswith("--first-page")]
    first = 1
    if "--first-page" in argv:
        first = int(argv[argv.index("--first-page") + 1]); pos.remove(str(first))
    st, out, start, end = pos[0], pos[1], pos[2], pos[3]
    cursor = pos[4] if len(pos) > 4 else None
    Path(out).mkdir(parents=True, exist_ok=True)
    save({"outdir": out, "start": start, "end": end, "cursor": cursor, "next_page": first, "done": False,
          "blocked_until": None, "runs": 0, "pages": 0, "log": []}, st)
    print("initialised", st)


def main():
    if sys.argv[1] == "--init":
        return init(sys.argv[2:])
    sp = Path(sys.argv[1])
    s = json.load(open(sp))
    if s["done"]:
        print("already done"); return
    if s["blocked_until"] and now() < datetime.fromisoformat(s["blocked_until"]):
        sys.exit(f"blocked until {s['blocked_until']}, not calling the API")
    out = Path(s["outdir"])
    fails503 = 0
    while True:
        url = f"{BASE}?limit={LIMIT}&end={quote(s['end'])}&" + (f"cursor={quote(s['cursor'])}" if s["cursor"] else f"start={quote(s['start'])}")
        dest = out / f"page_{s['next_page']:04d}.jsonl.gz"
        part = str(dest) + ".part"
        with tempfile.NamedTemporaryFile("w+", suffix=".hdr") as hdr:
            r = subprocess.run(["curl", "-sS", "--max-time", "170", "-o", part, "-D", hdr.name, "-w", "%{http_code}", url],
                               capture_output=True, text=True)
            code = r.stdout.strip()
            hdr.seek(0)
            h = {k.strip().lower(): v.strip() for k, v in (l.split(":", 1) for l in hdr if ":" in l)}
        stamp = now().isoformat(timespec="seconds")
        if code == "429":
            ra = float(h.get("retry-after", 86400) or 86400)
            s["blocked_until"] = (now() + timedelta(seconds=ra + 1800)).isoformat(timespec="seconds")
            s["log"].append(f"{stamp} 429 retry-after {ra} after {s['pages']} pages / {s['runs']} runs this walk")
            save(s, sp); Path(part).unlink(missing_ok=True)
            sys.exit(f"429 after {s['pages']} pages, {s['runs']} runs; blocked until {s['blocked_until']} (retry-after {ra} s)")
        if code == "503" and fails503 < MAX_503:
            fails503 += 1
            wait = float(h.get("retry-after", 60) or 60)
            print(f"{stamp} 503, waiting {wait} s ({fails503}/{MAX_503})", flush=True)
            Path(part).unlink(missing_ok=True); time.sleep(wait); continue
        if code != "200" or subprocess.run(["gzip", "-t", part]).returncode != 0:
            s["log"].append(f"{stamp} stopped: http {code!r} curl rc {r.returncode} {r.stderr.strip()[:200]}")
            save(s, sp); Path(part).unlink(missing_ok=True)
            sys.exit(f"stopped: http {code!r} {r.stderr.strip()[:200]}")
        fails503 = 0
        os.replace(part, dest)
        n = int(subprocess.run(f"gunzip -c {dest} | wc -l", shell=True, capture_output=True, text=True).stdout)
        s["runs"] += n; s["pages"] += 1; s["next_page"] += 1
        nxt = h.get("x-next-cursor")
        print(f"{stamp} {dest.name}: {n} lines (walk total {s['runs']}), rate headers: {[k for k in h if 'ratelimit' in k] or 'none'}", flush=True)
        if not nxt:
            s["done"] = True; s["log"].append(f"{stamp} done, {s['pages']} pages, {s['runs']} lines")
            save(s, sp); print("done"); return
        s["cursor"] = nxt
        save(s, sp)
        time.sleep(PAUSE)


if __name__ == "__main__":
    main()
