"""Card / relic ids that belong to MODS and test content, not to the game (2026-12-11, vocabulary cleanup; outstanding_experiments.md).

Vanilla ids never contain '-' (the old rule, still applied) and never contain '_RELIC' / '_MOD_CARD_' style tags. The ids below were found in the V12 vocabulary (124 relics and 125 cards that the UI catalog does not list):
mod relics are named <MOD>_RELIC_<NAME> or <NAME>_RELIC, mod cards <MOD>_MOD_CARD_<NAME>, <MOD>_OVERHAUL_CARD_<NAME>, <MOD>_EXPANSION_CARD_<NAME>; the rest are a few named mods and test / deprecated content.
`LINE` is a regex over a raw run line (make_split drops runs holding such an id as modded), `is_mod(id)` tests one id (the vocabulary). What is NOT here on purpose: relics / cards the catalog lacks because it was built from the v0.111.0 definitions
(Song Bow, Wuppy, Exercise Mat, Fool cards, ...); check those against current definitions before anything removes them."""
import re

_RELIC = r'(?:ANCIENT_AFFECTION_[A-Z0-9_]*|[A-Z0-9_]*_RELIC(?:_[A-Z0-9_]*)?|A_LIANG_NOOB|KEYSTONE_[A-Z0-9_]*|STARRUNES_[A-Z0-9_]*)'
_CARD = r'(?:[A-Z0-9_]*_MOD_CARD_[A-Z0-9_]*|[A-Z0-9_]*_OVERHAUL_CARD_[A-Z0-9_]*|[A-Z0-9_]*_EXPANSION_CARD_[A-Z0-9_]*|CARD_EDITOR_[A-Z0-9_]*|C_HH_[A-Z0-9_]*|DEPRECATED_CARD|DEATH_LINK_CURSE)'
LINE = re.compile(r'"(?:RELIC\.' + _RELIC + r'|CARD\.' + _CARD + r')"')
_ID = re.compile(r'^(?:RELIC\.' + _RELIC + r'|CARD\.' + _CARD + r'|' + _CARD + r'|' + _RELIC + r')$')


def is_mod(i):
    """True for a mod / test id (with or without the CARD. / RELIC. prefix)"""
    return "-" in i or bool(_ID.match(i))
