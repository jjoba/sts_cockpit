"""Bring data/raw up to date with the Spire Codex manifest. Only files that are missing or changed are downloaded.

  ../sts_cockpit_venv/bin/python -I scripts/pull_data.py [--dry-run] [--only v0.111.0] [--max-gb 20]

For each file in https://spire-codex.com/api/exports/runs/manifest it looks for a local copy (data/raw/ or any data/raw_*/ folder) of the manifest's exact size (--strict: and SHA-256). If there is none,
the file is downloaded to data/raw/<name>.<sha8>.part (resumable, a half-finished file is only ever continued for the same manifest hash), verified, and moved into place.
With --strict, SHA-256 of local files is cached in data/raw/.sha_cache.json by (size, mtime). Downloads are always verified against the manifest hash. The static per-patch files are not credit limited
(the paged API is, see pull_delta.py, the standard catch-up while the static files are down). Exit status 0 = ok; the last line is `PULL new=<n> changed=<names>` for the pipeline.

The newest build's file is rebuilt daily on the server, so a pull on a later day usually re-downloads that one file (several GB) and nothing else.
"""
import argparse, glob, hashlib, json, os, subprocess, sys

BASE = "https://spire-codex.com"
RAW = "data/raw"
CACHE = f"{RAW}/.sha_cache.json"


def curl(*args, **kw):
    # curl, not urllib: the python.org build has no system CA bundle
    return subprocess.run(["curl", "-sS", "--fail", *args], **kw)


def sha256(p, cache):
    key = f"{os.path.abspath(p)}"
    st = os.stat(p)
    hit = cache.get(key)
    if hit and hit[0] == st.st_size and hit[1] == int(st.st_mtime):
        return hit[2]
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    cache[key] = [st.st_size, int(st.st_mtime), h.hexdigest()]
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="list what would be downloaded and stop")
    ap.add_argument("--only", default="", help="comma separated builds (v0.111.0,...) to check; default all in the manifest")
    ap.add_argument("--strict", action="store_true", help="a local file counts as current only if its SHA-256 matches too (re-downloads files the server merely re-serialised)")
    ap.add_argument("--max-gb", type=float, default=0, help="stop before a download that would take the total above this (0 = no limit)")
    a = ap.parse_args()
    os.makedirs(RAW, exist_ok=True)
    manifest = json.loads(curl("--compressed", BASE + "/api/exports/runs/manifest", check=True, capture_output=True, text=True).stdout)
    print(f"manifest {manifest['generated_at']}: {len(manifest['versions'])} files", flush=True)
    cache = json.load(open(CACHE)) if os.path.exists(CACHE) else {}
    want = set(x for x in a.only.split(",") if x)
    todo, total = [], 0
    for ver, meta in manifest["versions"].items():
        if want and ver not in want:
            continue
        name = os.path.basename(meta["url"])
        locals_ = glob.glob(f"{RAW}/{name}") + glob.glob(f"data/raw_*/{name}")
        same = [p for p in locals_ if os.path.getsize(p) == meta["bytes"]]
        # the server rebuilds files, and an unchanged build can come out byte-for-byte different (same size, other SHA-256: seen for v0.84.0), so by default a local file of the
        # manifest's exact size counts as current; --strict also requires the hash
        if same and (not a.strict or any(sha256(p, cache) == meta["sha256"] for p in same)):
            continue
        todo.append((ver, name, meta)); total += meta["bytes"]
    json.dump(cache, open(CACHE, "w"))
    print(f"{len(todo)} files to download, {total / 1e9:.2f} GB: {[v for v, _, _ in todo]}", flush=True)
    if a.dry_run or not todo:
        print(f"PULL new={len(todo)} changed={','.join(v for v, _, _ in todo)}")
        return
    done, got = [], 0
    for ver, name, meta in todo:
        if a.max_gb and (got + meta["bytes"]) / 1e9 > a.max_gb:
            print(f"stopping before {ver}: --max-gb {a.max_gb} reached", flush=True)
            break
        dest, part = f"{RAW}/{name}", f"{RAW}/{name}.{meta['sha256'][:8]}.part"
        curl("-C", "-", "--retry", "5", "-o", part, BASE + meta["url"], check=True)
        if os.path.getsize(part) != meta["bytes"] or sha256(part, cache) != meta["sha256"]:
            os.remove(part)
            raise SystemExit(f"{ver}: size or SHA-256 does not match the manifest, partial file removed")
        os.replace(part, dest)   # the new file is newest, so scripts/sources.py prefers it over any older copy of the same name
        for old in glob.glob(f"{RAW}/{name}.*.part"):
            os.remove(old)
        cache.pop(os.path.abspath(part), None); sha256(dest, cache)
        json.dump(cache, open(CACHE, "w"))
        done.append(ver); got += meta["bytes"]
        print(f"ok {ver} {meta['bytes'] / 1e9:.2f} GB", flush=True)
    json.dump(manifest, open(f"{RAW}/manifest.json", "w"), indent=1)
    print(f"PULL new={len(done)} changed={','.join(done)}")


if __name__ == "__main__":
    main()
