"""Reads the game's own English text (localization/eng/*.json, plus the patch notes .md) out of the installed game's Godot data file (PCK format 3, files not encrypted) into
data/defs/game_<version>/localization_eng/. Used on 2026-12-13 to check the spire-codex entity files against the game itself (cards and relics: 0 differences at v0.115.0).

  python3 scripts/extract_pck_loc.py
"""
import struct, sys, os, json
P = os.path.expanduser("~/Library/Application Support/Steam/steamapps/common/Slay the Spire 2/SlayTheSpire2.app/Contents/Resources/Slay the Spire 2.pck")
def index(f):
    f.seek(0); h = f.read(4); assert h == b"GDPC", h
    ver, maj, mnr, pat = struct.unpack("<4I", f.read(16))
    out = {"fmt": ver, "godot": (maj, mnr, pat)}
    if ver >= 2:
        flags, base = struct.unpack("<IQ", f.read(12)); out["flags"], out["base"] = flags, base
        if ver >= 3:
            diro, = struct.unpack("<Q", f.read(8)); f.seek(diro)
        else: f.read(16 * 4)
    else: f.read(16 * 4); base = 0
    n, = struct.unpack("<I", f.read(4)); files = {}
    for _ in range(n):
        L, = struct.unpack("<I", f.read(4)); p = f.read(L).rstrip(b"\0").decode()
        off, size = struct.unpack("<QQ", f.read(16)); md5 = f.read(16); fl, = struct.unpack("<I", f.read(4))
        files[p] = (off + (base if ver >= 2 else 0), size, fl)
    out["files"] = files; return out
if __name__ == "__main__":
    f = open(P, "rb"); ix = index(f); rel = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "..")
    ver = json.load(open(os.path.join(os.path.dirname(P), "release_info.json")))["version"]
    out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "defs", f"game_{ver}", "localization_eng"); os.makedirs(out, exist_ok=True)
    for p, (off, size, fl) in ix["files"].items():
        if p.startswith("localization/eng/"):
            f.seek(off); open(os.path.join(out, os.path.basename(p)), "wb").write(f.read(size))
    print(ver, "->", out)
