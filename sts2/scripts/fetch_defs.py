"""Downloads the game's entity definitions for one game version from spire-codex.com (one request per file, ~16 requests, public entity endpoints, not the run pages that are rate limited)
into data/defs/entities_<version>/entities_eng/, the same layout as data/defs/entities_eng (v0.111.0, Nov 7). Compare with the game's own text with scripts/extract_pck_loc.py.

  ../sts_cockpit_venv/bin/python -I scripts/fetch_defs.py v0.115.0
"""
import sys, os, json, time, subprocess
ver = sys.argv[1]; ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ref = os.path.join(ROOT, "data", "defs", "entities_eng"); out = os.path.join(ROOT, "data", "defs", f"entities_{ver}", "entities_eng"); os.makedirs(out, exist_ok=True)
for f in sorted(os.listdir(ref)):
    if not f.endswith(".json"): continue
    name = f[:-5]
    r = subprocess.run(["curl", "-sS", "-m", "90", "-A", "sts-cockpit-research", f"https://spire-codex.com/api/{name}?lang=eng&version={ver}"], capture_output=True, text=True)   # curl: the venv python has no CA bundle
    try:
        d = json.loads(r.stdout)
    except Exception as e:
        print(f"{name}: {e} {r.stderr[:100]}"); continue
    json.dump(d, open(os.path.join(out, f), "w"), ensure_ascii=False)
    print(f"{name}: {len(d) if hasattr(d, '__len__') else d}", flush=True); time.sleep(1.5)
