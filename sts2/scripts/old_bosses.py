"""Seed -> act bosses for sts2 builds v0.98.0 to v0.108.0 (extends act_bosses.py, which covers v0.109.0 and later). Written 2026-12-06 from data, see analyses/sts2_oldboss/README.md; integrated into act_bosses.rebuilt_boss_labels the same day.

    from old_bosses import rebuild
    rebuild("K2M78N3N5P", ascension=10, theme="Overgrowth", build="v0.107.1")   # -> {'bosses': [...], 'second_boss_act3': ...}

`theme` is the act 1 theme as logged ("Overgrowth" or "Underdocks"); it is logged for every run, so it is not rebuilt.
Rules per build (all measured against the logged bosses, not read from old DLLs):
  seed hash        .NET Framework string hash of the 10-character seed (the game's StringHelper.GetDeterministicHashCodeOld)
  stream seed      (hash(seed) + hash(stream name)) mod 2^32
  generator        xoshiro256** (MegaRandom) for v0.107.1 and v0.108.0, System.Random (Knuth subtractive) for v0.107.0 and older
  layout           the v0.111.0 one (232 pre-draws, event shuffle, weak, regular, elites, boss, ancient)
  definitions      v0.111.0 plus, by build: Slithering Strangler untagged (< v0.108.0); DOORMAKER_BOSS in Aeonglass's slot (< v0.105.0); Hive gets TUNNELER_NORMAL last in the regular list
                   (v0.100.0 to v0.102.0: tag 1 and CHOMPERS_NORMAL tag 1; v0.98.0 to v0.99.1: tag 7 and CHOMPERS_NORMAL untagged); Underdocks has TOADPOLES_NORMAL instead of SEAPUNK_NORMAL
                   (alphabetical slot, no tags; v0.98.0 to v0.99.1). Builds v0.103.0 to v0.104.0 need only the Strangler and Doormaker changes.
Where it fails: the same A0-A2 (and, in the oldest builds, up to about A5) unseen-boss-first history effect as the newer builds; players with locked epochs; modded runs.
"""
import copy, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import act_bosses as ab   # act_bosses imports this module lazily (inside functions), so there is no import cycle

M32 = 0xFFFFFFFF


def s32(x):
    x &= M32
    return x - (1 << 32) if x >> 31 else x


def old_hash(s):
    h1 = 352654597; h2 = h1; n = len(s); i = 0
    while i < n:
        h1 = s32(((h1 << 5) + h1) ^ ord(s[i]))
        if i == n - 1:
            break
        h2 = s32(((h2 << 5) + h2) ^ ord(s[i + 1]))
        i += 2
    return (s32(h1) + s32(s32(h2) * 1566083941)) & M32


class NetRandom:
    """System.Random(int seed): Knuth subtractive generator with int32 wraparound"""
    MBIG = 2147483647

    def __init__(self, seed):
        seed = s32(seed); sub = 2147483647 if seed == -2147483648 else abs(seed)
        mj = s32(161803398 - sub); a = [0] * 56; a[55] = mj; mk = 1
        for i in range(1, 55):
            ii = (21 * i) % 55; a[ii] = mk; mk = s32(mj - mk)
            if mk < 0:
                mk += self.MBIG
            mj = a[ii]
        for _ in range(4):
            for i in range(1, 56):
                a[i] = s32(a[i] - a[1 + (i + 30) % 55])
                if a[i] < 0:
                    a[i] += self.MBIG
        self.a, self.inext, self.inextp = a, 0, 21

    def next_double(self):
        self.inext += 1
        if self.inext >= 56: self.inext = 1
        self.inextp += 1
        if self.inextp >= 56: self.inextp = 1
        r = s32(self.a[self.inext] - self.a[self.inextp])
        if r == self.MBIG: r -= 1
        if r < 0: r += self.MBIG
        self.a[self.inext] = r
        return r * (1.0 / self.MBIG)

    def next_int(self, n):
        return int(self.next_double() * n)


def ver(b):
    return tuple(int(x) for x in b[1:].split("."))


def defs_for_build(build):
    v = ver(build); d = copy.deepcopy(ab.defs_for("v0.111.0"))
    if v < (0, 108, 0):
        for e in d["Overgrowth"]["encounters"]:
            if e["id"] == "SLITHERING_STRANGLER_NORMAL": e["tags"] = []
    if v < (0, 105, 0):
        for e in d["Glory"]["encounters"]:
            if e["id"] == "AEONGLASS_BOSS": e["id"] = "DOORMAKER_BOSS"
    if v < (0, 103, 0):
        enc = d["Hive"]["encounters"]; reg = [i for i, e in enumerate(enc) if e["room"] == 1 and not e["weak"]]
        t = copy.deepcopy(enc[reg[0]]); t["id"] = "TUNNELER_NORMAL"; t["tags"] = [1] if v >= (0, 100, 0) else [7]; enc.insert(reg[-1] + 1, t)
        for e in enc:
            if e["id"] == "CHOMPERS_NORMAL": e["tags"] = [1] if v >= (0, 100, 0) else []
    if v < (0, 100, 0):
        enc = d["Underdocks"]["encounters"]; i = [k for k, e in enumerate(enc) if e["id"] == "SEAPUNK_NORMAL"][0]
        t = copy.deepcopy(enc[i]); t["id"] = "TOADPOLES_NORMAL"; t["tags"] = []; enc.pop(i)
        regs = [k for k, e in enumerate(enc) if e["room"] == 1 and not e["weak"]]
        n_before = len([k for k in regs if enc[k]["id"] < "TOADPOLES_NORMAL"])
        enc.insert(regs[n_before] if n_before < len(regs) else regs[-1] + 1, t)
    return d


_DEFS = {}


def rebuild(seed, ascension, theme, build):
    v = ver(build)
    if v >= (0, 109, 0) or len(seed) != 10:
        raise ValueError("use act_bosses.run_bosses for v0.109.0+ (12-character seeds)")
    if build not in _DEFS: _DEFS[build] = defs_for_build(build)
    net = v < (0, 107, 1)
    old_stream = ab.stream
    ab.stream = lambda sd, name: (NetRandom if net else ab.MegaRandom)((old_hash(sd) + old_hash(name)) & M32)
    try:
        acts = ab.run_rooms(seed, ascension, False, theme, defs=_DEFS[build])
    finally:
        ab.stream = old_stream
    out = {"bosses": [a["boss"] for a in acts]}
    if "boss2" in acts[2]: out["second_boss_act3"] = acts[2]["boss2"]
    return out


def supports(build, seed):
    """True for the builds and seed format these rules cover: v0.98.0 to v0.108.0 with a 10-character seed (the `old`-prefixed seeds of newer builds are migrated saves, not covered)"""
    try:
        v = ver(build)
    except Exception:
        return False
    return (0, 98, 0) <= v < (0, 109, 0) and len(seed or "") == 10 and not (seed or "").lower().startswith("old")
