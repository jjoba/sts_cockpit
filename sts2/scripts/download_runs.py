"""Download every per-patch run export listed in the Spire Codex manifest, resumable, SHA-256 verified."""
import hashlib, json, subprocess, sys
from pathlib import Path

BASE = "https://spire-codex.com"
out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
# curl, not urllib: the python.org build has no system CA bundle
manifest = json.loads(subprocess.run(["curl", "-sS", "--fail", "--compressed", BASE + "/api/exports/runs/manifest"], check=True, capture_output=True, text=True).stdout)
(out / "manifest.json").write_text(json.dumps(manifest, indent=1))
print(f"manifest {manifest['generated_at']}: {len(manifest['versions'])} files", flush=True)

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

for ver, meta in manifest["versions"].items():
    dest = out / Path(meta["url"]).name
    if dest.exists() and dest.stat().st_size == meta["bytes"] and sha(dest) == meta["sha256"]:
        print("ok (cached)", ver, flush=True)
        continue
    subprocess.run(["curl", "-sS", "--fail", "-C", "-", "--retry", "5", "-o", str(dest), BASE + meta["url"]], check=True)
    status = "ok" if sha(dest) == meta["sha256"] else "SHA MISMATCH"
    print(status, ver, dest.stat().st_size, flush=True)
