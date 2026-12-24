"""Build eras for the V12 model (scripts/build_eras.json): era_of(build) -> index, build vocabulary for the per-build deltas.

  build_eras.era_of("v0.107.1")     -> 3
  build_eras.N_ERAS                 number of eras
A build below the first era or newer than the last one uses the nearest era (first / last). Builds that are not release builds (rc, NON-RELEASE-VERSION) are not in the data."""
import json, os

_P = os.path.join(os.path.dirname(os.path.abspath(__file__)), "build_eras.json")
_T = json.load(open(_P))
ERAS = _T["eras"]
N_ERAS = len(ERAS)
MIN_BUILD_RUNS = _T["min_build_runs"]


def vkey(b):
    return tuple(int(x) for x in b[1:].split("."))


_STARTS = [vkey(e["from"]) for e in ERAS]
# the nine eras the 12.0.0 models were trained with (their vocabularies have no `era_from` key): a model keeps the era table it was trained with, whatever build_eras.json says now
LEGACY_FROM = ["v0.98.0", "v0.100.0", "v0.103.0", "v0.105.0", "v0.108.0", "v0.109.0", "v0.111.1", "v0.113.0", "v0.114.0"]
CURRENT_FROM = [e["from"] for e in ERAS]


def table(vocab=None):
    """era start versions of a model: its vocabulary's `era_from` (written by train_v12.py --prepare), else the legacy nine"""
    return (vocab or {}).get("era_from") or LEGACY_FROM


def era_index(build, from_list):
    starts = [vkey(x) for x in from_list]
    try:
        v = vkey(build)
    except Exception:
        return len(starts) - 1
    k = 0
    for i, s in enumerate(starts):
        if v >= s:
            k = i
    return k


def era_of(build):
    try:
        v = vkey(build)
    except Exception:
        return N_ERAS - 1
    k = 0
    for i, s in enumerate(_STARTS):
        if v >= s:
            k = i
    return k
