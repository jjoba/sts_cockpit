'''
Rebuilds the act bosses of a run from its seed (experiments item 16). The raw runs log a boss only through its fight (a damage_taken entry on floor 16, 33 or 50), so runs
that died earlier have none. The game fixes them with the seed, so they can be recreated for every run with a seed_played:

    from act_bosses import run_bosses
    run_bosses(event)  # {'act1': 'Hexaghost', 'act2': 'Champ', 'act3': 'Time Eater', 'act3_second': 'Awakened One'}  (act3_second is only fought at A20)

How the game does it (matches the logs, see scripts/validate_act_bosses.py): one monster RNG per run (libgdx RandomXS128 seeded with the seed) that is not reseeded between
acts. Each act first draws its monster lists with float rolls, weak (3, then 2 in acts 2 and 3), the first strong one re-rolled until it is not excluded by the last weak
one, 12 more strong ones, then 10 elites, each roll skipped when it repeats the previous entry (the same as the second to last for the hallway lists). Then one long is drawn,
used to seed a java.util.Random that shuffles the act's boss list, and the first entry is the act boss (the second entry is the second act 3 boss at A20). The lists are
rebuilt only because their number of draws moves the stream; they are checked against the logged fights (first weak, strong and elite fights match 99.9%).

Accuracy against the bosses that are logged: 99.9% at A5 and above, 99.8% at A1-A4, about 94% at A0 (the game puts bosses the player has not seen yet first, which depends on
the player's history, not the seed). Act 3 uses table values recalled from the game (weights and exclusions) that are checked only through the boss match (99.7%).
'''

from functools import lru_cache

import numpy as np

M64 = (1 << 64) - 1
F32 = np.float32

def _mm3(x):
    x &= M64
    x ^= x >> 33
    x = (x * 0xff51afd7ed558ccd) & M64
    x ^= x >> 33
    x = (x * 0xc4ceb9fe1a85ec53) & M64
    x ^= x >> 33
    return x

class XS128:
    # libgdx RandomXS128, the generator behind the game's Random
    def __init__(self, seed):
        s0 = _mm3((seed & M64) or (1 << 63))
        self.a, self.b = s0, _mm3(s0)

    def next_long(self):
        s1, s0 = self.a, self.b
        self.a = s0
        s1 ^= (s1 << 23) & M64
        self.b = (s1 ^ s0 ^ (s1 >> 17) ^ (s0 >> 26)) & M64
        return (self.b + s0) & M64

    def next_float(self):
        return F32(self.next_long() >> 40) * F32(1.0 / (1 << 24))

class JavaRandom:
    # java.util.Random, only what Collections.shuffle needs
    def __init__(self, seed):
        self.seed = ((seed & M64) ^ 0x5DEECE66D) & ((1 << 48) - 1)

    def _next(self, bits):
        self.seed = (self.seed * 0x5DEECE66D + 0xB) & ((1 << 48) - 1)
        v = self.seed >> (48 - bits)
        return v - (1 << 32) if bits == 32 and v >> 31 else v

    def next_int(self, bound):
        r = self._next(31)
        m = bound - 1
        if bound & m == 0:
            return (bound * r) >> 31
        u = r
        while True:
            r = u % bound
            if u - r + m < (1 << 31):
                return r
            u = self._next(31)

def java_shuffle(items, rnd):
    items = list(items)
    for i in range(len(items), 1, -1):
        j = rnd.next_int(i)
        items[i - 1], items[j] = items[j], items[i - 1]
    return items

def _norm(table):
    total = F32(0)
    for _, w in table:
        total = F32(total + F32(w))
    return [(n, F32(F32(w) / total)) for n, w in table]

def _roll(table, x):
    cum = F32(0)
    for n, w in table:
        cum = F32(cum + w)
        if x < cum:
            return n
    return 'ERROR'

# Per act: weak table and count, strong table, elite table, strong exclusions by the last weak monster, boss list in the game's order (it matters for the shuffle)
ACTS = [
    {'weak': _norm([('Cultist', 2), ('Jaw Worm', 2), ('2 Louse', 2), ('Small Slimes', 2)]), 'n_weak': 3,
     'strong': _norm([('Gremlin Gang', 1), ('Lots of Slimes', 1), ('Red Slaver', 1), ('Exordium Thugs', 1.5), ('Exordium Wildlife', 1.5), ('Blue Slaver', 2), ('Looter', 2),
                      ('Large Slime', 2), ('3 Louse', 2), ('2 Fungi Beasts', 2)]),
     'elite': _norm([('Gremlin Nob', 1), ('Lagavulin', 1), ('3 Sentries', 1)]),
     'exclude': {'Looter': ['Exordium Thugs'], 'Blue Slaver': ['Red Slaver', 'Exordium Thugs'], '2 Louse': ['3 Louse'], 'Small Slimes': ['Large Slime', 'Lots of Slimes']},
     'boss': ['The Guardian', 'Hexaghost', 'Slime Boss']},
    {'weak': _norm([('Spheric Guardian', 2), ('Chosen', 2), ('Shell Parasite', 2), ('3 Byrds', 2), ('2 Thieves', 2)]), 'n_weak': 2,
     'strong': _norm([('Chosen and Byrds', 2), ('Sentry and Sphere', 2), ('Cultist and Chosen', 3), ('3 Cultists', 3), ('Shelled Parasite and Fungi', 3), ('Snecko', 4),
                      ('Snake Plant', 6), ('Centurion and Healer', 6)]),
     'elite': _norm([('Gremlin Leader', 1), ('Slavers', 1), ('Book of Stabbing', 1)]),
     'exclude': {'Spheric Guardian': ['Sentry and Sphere'], '3 Byrds': ['Chosen and Byrds'], 'Chosen': ['Chosen and Byrds', 'Cultist and Chosen']},
     'boss': ['Automaton', 'Collector', 'Champ']},
    {'weak': _norm([('3 Darklings', 2), ('Orb Walker', 2), ('3 Shapes', 2)]), 'n_weak': 2,
     'strong': _norm([('Spire Growth', 1), ('Transient', 1), ('4 Shapes', 1), ('Maw', 1), ('Sphere and 2 Shapes', 1), ('Jaw Worm Horde', 1), ('3 Darklings', 1), ('Writhing Mass', 1)]),
     'elite': _norm([('Giant Head', 2), ('Nemesis', 2), ('Reptomancer', 2)]),
     'exclude': {'3 Darklings': ['3 Darklings'], 'Orb Walker': ['Orb Walker'], '3 Shapes': ['4 Shapes']},
     'boss': ['Awakened One', 'Time Eater', 'Donu and Deca']},
]

def _fill(rng, table, count, elite, lst):
    i = 0
    while i < count:
        if not lst:
            lst.append(_roll(table, rng.next_float()))
        else:
            pick = _roll(table, rng.next_float())
            if pick == lst[-1] or (not elite and len(lst) > 1 and pick == lst[-2]):
                i -= 1
            else:
                lst.append(pick)
        i += 1

@lru_cache(maxsize = 4096)
def _seed_acts(seed, acts):
    return tuple(_seed_acts_uncached(seed, acts))

def seed_acts(seed, acts = 3):
    return [dict(a) for a in _seed_acts(seed, acts)]

def _seed_acts_uncached(seed, acts):
    # Per act {'monsters': hallway fights in order, 'elites': elite fights in order, 'bosses': the shuffled boss list} for a seed (int, the signed long of seed_played); cached per seed
    rng = XS128(seed)
    out = []
    for act in ACTS[:acts]:
        monsters, elites = [], []
        _fill(rng, act['weak'], act['n_weak'], False, monsters)
        while True:
            first = _roll(act['strong'], rng.next_float())
            if first not in act['exclude'].get(monsters[-1], []):
                break
        monsters.append(first)
        _fill(rng, act['strong'], 12, False, monsters)
        _fill(rng, act['elite'], 10, True, elites)
        bosses = java_shuffle(act['boss'], JavaRandom(_signed(rng.next_long())))
        out.append({'monsters': monsters, 'elites': elites, 'bosses': bosses})
    return out

def _signed(x):
    return x - (1 << 64) if x >> 63 else x

def run_bosses(event):
    '''Bosses of a raw run event, or None if it has no seed. act3_second is the second act 3 boss, fought at A20 only.'''
    seed = event.get('seed_played')
    if seed in (None, ''):
        return None
    try:
        acts = seed_acts(int(seed))
    except (TypeError, ValueError):
        return None
    return {'act1': acts[0]['bosses'][0], 'act2': acts[1]['bosses'][0], 'act3': acts[2]['bosses'][0], 'act3_second': acts[2]['bosses'][1]}
