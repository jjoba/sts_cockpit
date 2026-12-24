"""Where the rebuilt act bosses are trusted (decision of 2026-12-06): one table, read by make_snapshots.py (training labels) AND the UI engine, so training and inference mask the same cells.

  boss_mask.masked(build, ascension, act)   True = the boss input of that act is all-zero ('unknown') for this build and ascension
  boss_mask.min_ascension(build, act)       first ascension with a trusted boss (11 = never)

Table: scripts/boss_mask.json, written by make_boss_mask.py. Per build and act, min_asc = 1 + the highest ascension below 10 whose cell (n >= min_cell_n runs) has a rebuild accuracy under `threshold` against
the logged bosses, but never below `floor_asc` (A0-A2 are always masked: the game shows bosses the player has not seen first, which needs history); 11 when A10 itself is under the threshold (v0.105.0 act 3).
A build that is not in the table (a new patch) uses the newest build's entry. Co-op, `old`-prefixed seeds and runs a rule set cannot rebuild have no label at all (blank), whatever this table says."""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
PATH = os.path.join(HERE, "boss_mask.json")
_T = {}


def _vkey(b):
    return tuple(int(x) for x in b[1:].split("."))


def table():
    if not _T:
        _T.update(json.load(open(PATH)))
    return _T


def min_ascension(build, act):
    t = table()["min_asc"]
    if build not in t:
        known = [b for b in t if _vkey(b) <= _vkey(build)]
        build = max(known, key=_vkey) if known else max(t, key=_vkey)
    return t[build][act - 1]


def masked(build, ascension, act):
    return ascension < min_ascension(build, act)
