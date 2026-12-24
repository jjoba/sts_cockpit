'''
Rebuilds the act bosses (and the hallway, elite and event draws) of an sts2 run from its seed string. Companion of scripts/act_bosses.py for sts1.

    from act_bosses import run_bosses
    run_bosses("XBWUYKUSX0DW", ascension=10)
    # {'act1_theme': 'Overgrowth', 'bosses': ['VANTOM_BOSS', 'KNOWLEDGE_DEMON_BOSS', 'QUEEN_BOSS'], 'second_boss_act3': 'AEONGLASS_BOSS'}

Source of every rule below: the game's own code (sts2.dll, v0.111.0), read with sts2/scripts/il_dump.py, not guessed. Written 2026-11-14.

    seed string -> canonical (upper case, O->0, I->1, trimmed); a leading "old" selects the pre-v0.109 hash of the rest (not implemented here)
    run seed  = XxHash64(utf8(seed))                             (System.IO.Hashing, seed 0)
    stream    = MegaRandom(run seed + XxHash64(utf8(name)))      (name is the snake case RunRngType: "up_front", "shuffle", ...; "act_selection" for the acts)
    MegaRandom = xoshiro256** seeded by four splitmix64 outputs; NextDouble = (u64 >> 11) * 2^-53; Next(n) = int(NextDouble * n); every call is one draw
    act themes: stream "act_selection", first draw floor(u * 2) -> 0 Overgrowth, 1 Underdocks (acts 2 and 3 are always Hive and Glory)
    rooms: stream "up_front", one stream for the whole run:
      232 draws first (2 are the shared ancient subset, the rest come before room generation; found by scan, 93% to 98% matches only at exactly 232)
      per act: shuffle of events (own events + 18 shared: count - 1 draws), then the weak hallway fights (3, 3, 2, 2 by act), then the regular hallway
      fights up to the act's room count (15, 15, 14, 13; one less with more than one player), then 15 elites, then the boss = floor(u * 3) of the act's
      boss list in the game's order, then one draw for the ancient.
      A hallway or elite pick is made from a bag of the matching encounters (all weight 1): draw u, pick floor(u * len(bag)) and re-draw until the pick
      shares no tag with the previous pick and is not the same encounter (if no entry qualifies, one plain draw); the pick leaves the bag, a new bag
      is filled when it is empty.
      At ascension 10 or more act 3 gets a second boss: floor(u * 2) of the act 3 bosses without the first (after all three acts).
Where it fails: A0 to A2 (the game shows bosses the player has not seen first, which depends on history), players with locked epochs (their event pool
is smaller, so every later draw moves), and builds before v0.109.1 (a different generator and hash; see validate_act_bosses.py).
'''
import json, os

M64 = (1 << 64) - 1
_P1, _P2, _P3, _P4, _P5 = 11400714785074694791, 14029467366897019727, 1609587929392839161, 9650029242287828579, 2870177450012600261
import boss_rules
_HERE = os.path.dirname(os.path.abspath(__file__))
_DEFS = {}


def defs_for(rules):
    """the act definitions (encounter lists, room counts) of a rule set registered in boss_rules.json"""
    if rules not in _DEFS:
        _DEFS[rules] = json.load(open(os.path.join(_HERE, boss_rules.load()["rules"][rules]["defs"])))
    return _DEFS[rules]


DEFS = defs_for(boss_rules.load()["latest_rules"])   # the newest rules, the default for callers that name none
N_SHARED_EVENTS = 18
PRE_DRAWS = 232


def _rotl(x, k):
    return ((x << k) | (x >> (64 - k))) & M64


def _round(acc, v):
    return (_rotl((acc + v * _P2) & M64, 31) * _P1) & M64


def xxh64(data):
    # XXH64 with seed 0, checked against the xxhash package
    n, i = len(data), 0
    if n >= 32:
        v = [(_P1 + _P2) & M64, _P2, 0, (-_P1) & M64]
        while i + 32 <= n:
            for j in range(4):
                v[j] = _round(v[j], int.from_bytes(data[i + 8 * j:i + 8 * j + 8], "little"))
            i += 32
        h = (_rotl(v[0], 1) + _rotl(v[1], 7) + _rotl(v[2], 12) + _rotl(v[3], 18)) & M64
        for j in range(4):
            h = ((h ^ _round(0, v[j])) * _P1 + _P4) & M64
    else:
        h = _P5
    h = (h + n) & M64
    while i + 8 <= n:
        h = (_rotl(h ^ _round(0, int.from_bytes(data[i:i + 8], "little")), 27) * _P1 + _P4) & M64
        i += 8
    if i + 4 <= n:
        h = (_rotl(h ^ ((int.from_bytes(data[i:i + 4], "little") * _P1) & M64), 23) * _P2 + _P3) & M64
        i += 4
    while i < n:
        h = (_rotl(h ^ ((data[i] * _P5) & M64), 11) * _P1) & M64
        i += 1
    h ^= h >> 33; h = (h * _P2) & M64; h ^= h >> 29; h = (h * _P3) & M64
    return h ^ (h >> 32)


def canonical(seed):
    return seed.upper().replace("O", "0").replace("I", "1").strip()


class MegaRandom:
    def __init__(self, seed):
        x, st = seed & M64, []
        for _ in range(4):
            x = (x + 0x9E3779B97F4A7C15) & M64
            z = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & M64
            z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
            st.append(z ^ (z >> 31))
        self.s0, self.s1, self.s2, self.s3 = st

    def next_double(self):
        s0, s1, s2, s3 = self.s0, self.s1, self.s2, self.s3
        r = (_rotl((s1 * 5) & M64, 7) * 9) & M64
        t = (s1 << 17) & M64
        s2 ^= s0; s3 ^= s1; s1 ^= s2; s0 ^= s3; s2 ^= t; s3 = _rotl(s3, 45)
        self.s0, self.s1, self.s2, self.s3 = s0, s1, s2, s3
        return (r >> 11) * (1.0 / (1 << 53))

    def next_int(self, n):
        return int(self.next_double() * n)


def stream(seed, name):
    return MegaRandom((xxh64(canonical(seed).encode("utf-8")) + xxh64(name.encode("utf-8"))) & M64)


def act1_theme(seed):
    return ("Overgrowth", "Underdocks")[stream(seed, "act_selection").next_int(2)]


def _shares(a, b):
    return b is not None and bool(set(a["tags"]) & set(b["tags"]))


def _grab(bag, rng, pred):
    n = len(bag)
    if n == 0 or (pred is not None and not any(pred(e) for e in bag)):
        return None
    while True:
        u, cum, idx = rng.next_double() * n, 0.0, -1
        for i in range(n):
            cum += 1.0
            if u < cum:
                idx = i
                break
        if idx < 0:
            return None
        if pred is None or pred(bag[idx]):
            return bag.pop(idx)


def _add(bag, rng, out):
    last = out[-1] if out else None
    pick = _grab(bag, rng, lambda p: not _shares(p, last) and p is not last)
    if pick is None:
        pick = _grab(bag, rng, None)
    if pick is not None:
        out.append(pick)


OLD_LAYOUT = {"pre_draws": 232, "event_draws": True, "after_boss": 1, "act_gap": 0}


def layout(defs):
    """draws outside the room picks: v0.111.0 layout unless the defs file carries a measured `_layout` (v0.114.0: 14 draws before act 1, no event shuffle, one draw before acts 2 and 3)"""
    return {**OLD_LAYOUT, **defs.get("_layout", {})}


def _act(rng, act, multiplayer, defs):
    d = defs[act]; enc = d["encounters"]; lay = layout(defs)
    weak = [e for e in enc if e["room"] == 1 and e["weak"]]
    regular = [e for e in enc if e["room"] == 1 and not e["weak"]]
    elite = [e for e in enc if e["room"] == 2]
    boss = [e for e in enc if e["room"] == 3]
    if lay["event_draws"]:
        for _ in range(d["own_events"] + N_SHARED_EVENTS - 1):
            rng.next_double()
    hallway, bag = [], []
    for _ in range(d["n_weak"]):
        bag = bag or list(weak)
        _add(bag, rng, hallway)
    bag = []
    for _ in range(d["n_weak"], d["base_rooms"] - (1 if multiplayer else 0)):
        bag = bag or list(regular)
        _add(bag, rng, hallway)
    elites, bag = [], []
    for _ in range(15):
        bag = bag or list(elite)
        _add(bag, rng, elites)
    b = boss[rng.next_int(len(boss))]
    for _ in range(lay["after_boss"]):
        rng.next_double()  # the ancient
    return {"hallway": [e["id"] for e in hallway], "elites": [e["id"] for e in elites], "boss": b["id"]}


def run_rooms(seed, ascension=0, multiplayer=False, act1=None, defs=None):
    """per act {'hallway', 'elites', 'boss'} in the order the game draws them; act 3 also has 'boss2' from A10"""
    defs = defs or DEFS
    rng = stream(seed, "up_front")
    for _ in range(layout(defs)["pre_draws"]):
        rng.next_double()
    acts = []
    for i, a in enumerate((act1 or act1_theme(seed), "Hive", "Glory")):
        if i:
            for _ in range(layout(defs)["act_gap"]):
                rng.next_double()
        acts.append(_act(rng, a, multiplayer, defs))
    if ascension >= 10:
        rest = [e["id"] for e in defs["Glory"]["encounters"] if e["room"] == 3 and e["id"] != acts[2]["boss"]]
        acts[2]["boss2"] = rest[rng.next_int(len(rest))]
    return acts


def run_bosses(seed, ascension=0, multiplayer=False, act1=None):
    acts = run_rooms(seed, ascension, multiplayer, act1)
    out = {"act1_theme": act1 or act1_theme(seed), "bosses": [a["boss"] for a in acts]}
    if "boss2" in acts[2]:
        out["second_boss_act3"] = acts[2]["boss2"]
    return out


VANILLA_ACTS = [("ACT.OVERGROWTH", "ACT.UNDERDOCKS"), ("ACT.HIVE",), ("ACT.GLORY",)]


def _legacy(r):
    """True for the v0.98.0-v0.108.0 runs that old_bosses.py rebuilds (10-character seeds; added 2026-12-06)"""
    import old_bosses
    return old_bosses.supports(r.get("build_id") or "", r.get("seed") or "")


def rebuildable(r):
    """True when the rules apply to this run: a build that boss_rules.json says the rebuild works on (at least act 1), standard or Dread mode without modifiers (Dread checked 2026-12-23: the rebuilt
    bosses match the fought ones in 99.9% / 99.8% / 99.9% of 4,297 / 1,586 / 840 Dread runs for acts 1 / 2 / 3, 653 of 654 second act-3 bosses; 12-06 to 12-18 pulls), the vanilla acts, solo,
    not an `old` seed. Builds never checked, or that failed the check, are not rebuilt: a label from rules that no longer fit the game would be wrong without showing it."""
    seed, acts = r.get("seed") or "", r.get("acts") or []
    legacy = _legacy(r)
    return ((legacy or boss_rules.valid_through(r.get("build_id") or "") >= 1) and r.get("game_mode") in ("standard", "dread") and not r.get("modifiers") and len(r.get("players", [])) == 1
            and not seed.lower().startswith("old") and len(acts) >= 3 and all(acts[i] in VANILLA_ACTS[i] for i in range(3)))


def rebuilt_boss_labels(r):
    """(boss1, boss2, boss3, boss3b) ids as the logs write them (no ENCOUNTER. prefix); boss3b is the A10+ second act 3 boss. '' where the run cannot be rebuilt or the build's rules
    are only validated up to an earlier act (boss_rules.valid_through)."""
    if not rebuildable(r):
        return ("", "", "", "")
    b = r["build_id"]
    if _legacy(r):   # v0.98.0 to v0.108.0: raw rebuild, the unreliable build x ascension cells are masked by boss_mask.py where the labels are used (make_snapshots.py)
        import old_bosses
        o = old_bosses.rebuild(r["seed"], r["ascension"], "Overgrowth" if r["acts"][0] == "ACT.OVERGROWTH" else "Underdocks", b)
        return (o["bosses"][0], o["bosses"][1], o["bosses"][2], o.get("second_boss_act3", ""))
    k = boss_rules.valid_through(b)
    o = run_rooms(r["seed"], r["ascension"], False, "Overgrowth" if r["acts"][0] == "ACT.OVERGROWTH" else "Underdocks", defs=defs_for(boss_rules.rules_for(b)))
    lab = (o[0]["boss"], o[1]["boss"], o[2]["boss"], o[2].get("boss2", ""))
    return tuple(x if i < k or (i == 3 and k >= 3) else "" for i, x in enumerate(lab))
