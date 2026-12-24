"""Card and relic combinations tested by scripts/interaction_bench.py.

Ids are the ones in the snapshot files: cards without the CARD. prefix, relics with RELIC.. A combination is a tuple of 2 or 3 items.

  CURATED     Hypothesised synergies from the sts1 list and the card names (Barricade + Body Slam, Corruption + Feel No Pain, Accuracy + shiv makers, orb and focus cards).
              The sts2 card text was NOT checked against the game for these, treat them as plausible, not proven. A combination missing from the data is skipped.
              Necrobinder and Regent have no curated entries: their combos come from the discovered list.
  discovered  Data-driven candidates, chosen without looking at the model: per character, the item pairs (card + card, card + relic) with the highest lift
              P(a and b) / (P(a) P(b)) among rows from floor 25 on, in the finetune training rows, with enough support. High lift means players build the two together.
  null        Random pairs of common cards of the character that are not in either list. They show how big the leftover is for pairs that should show nothing.
"""
import itertools
import numpy as np
import pandas as pd
import scipy.sparse as sp

CURATED = {
    "IRONCLAD": [
        (("BARRICADE", "BODY_SLAM"), "Barricade keeps block, Body Slam hits for it"),
        (("BARRICADE", "ENTRENCH"), "Entrench doubles the block Barricade keeps"),
        (("ENTRENCH", "BODY_SLAM"), "Entrench doubles block, Body Slam hits for it"),
        (("JUGGERNAUT", "BARRICADE"), "Block gained every turn feeds Juggernaut"),
        (("JUGGERNAUT", "BODY_SLAM"), "Block gained deals damage and Body Slam adds more"),
        (("BARRICADE", "ENTRENCH", "BODY_SLAM"), "The full block deck"),
        (("CORRUPTION", "FEEL_NO_PAIN"), "Free skills exhaust, each exhaust gives block"),
        (("CORRUPTION", "DARK_EMBRACE"), "Free skills exhaust, each exhaust draws"),
        (("CORRUPTION", "FIEND_FIRE"), "Exhaust the hand for damage, skills are free"),
        (("CORRUPTION", "SECOND_WIND"), "Free skills exhaust, Second Wind exhausts the hand"),
        (("DARK_EMBRACE", "FEEL_NO_PAIN"), "Exhaust engine: draw and block"),
        (("DARK_EMBRACE", "BURNING_PACT"), "Burning Pact exhausts and draws, Dark Embrace draws again"),
        (("FEEL_NO_PAIN", "BURNING_PACT"), "Burning Pact exhausts, Feel No Pain blocks"),
        (("FEEL_NO_PAIN", "SECOND_WIND"), "Second Wind exhausts the hand, Feel No Pain blocks for each"),
        (("DARK_EMBRACE", "SECOND_WIND"), "Second Wind exhausts the hand, Dark Embrace draws for each"),
        (("RUPTURE", "BLOODLETTING"), "Self damage gives strength"),
        (("RUPTURE", "OFFERING"), "Offering loses HP for strength and draws"),
        (("RUPTURE", "HEMOKINESIS"), "Self damage gives strength"),
        (("DEMON_FORM", "WHIRLWIND"), "Whirlwind hits many times, each hit gets the strength"),
        (("DEMON_FORM", "SWORD_BOOMERANG"), "Sword Boomerang hits many times, each hit gets the strength"),
        (("DEMON_FORM", "TWIN_STRIKE"), "Multi hit attack gets the strength each hit"),
        (("INFLAME", "WHIRLWIND"), "Whirlwind hits many times, each hit gets the strength"),
    ],
    "SILENT": [
        (("ACCURACY", "BLADE_DANCE"), "Accuracy boosts the shivs Blade Dance makes"),
        (("ACCURACY", "INFINITE_BLADES"), "Accuracy boosts the shivs Infinite Blades makes"),
        (("ACCURACY", "CLOAK_AND_DAGGER"), "Accuracy boosts the shiv Cloak and Dagger makes"),
        (("ACCURACY", "HIDDEN_DAGGERS"), "Accuracy boosts the shivs Hidden Daggers makes"),
        (("ACCURACY", "FAN_OF_KNIVES"), "Accuracy boosts the shivs Fan of Knives makes"),
        (("AFTERIMAGE", "BLADE_DANCE"), "Many cheap cards, Afterimage blocks for each"),
        (("AFTERIMAGE", "INFINITE_BLADES"), "A free card each turn, Afterimage blocks for each"),
        (("AFTERIMAGE", "FAN_OF_KNIVES"), "Many cheap cards, Afterimage blocks for each"),
        (("ENVENOM", "BLADE_DANCE"), "Shivs hit many times, each applies poison"),
        (("ENVENOM", "FAN_OF_KNIVES"), "Shivs hit many times, each applies poison"),
        (("ENVENOM", "DAGGER_SPRAY"), "Multi hit attacks apply poison each hit"),
        (("NOXIOUS_FUMES", "ENVENOM"), "Two poison engines"),
        (("ACCURACY", "BLADE_DANCE", "INFINITE_BLADES"), "The full shiv deck"),
    ],
    "DEFECT": [
        (("LOOP", "BALL_LIGHTNING"), "Loop triggers the front orb again every turn"),
        (("LOOP", "CAPACITOR"), "More orb slots, the front orb triggers twice"),
        (("LOOP", "LIGHTNING_ROD"), "Loop triggers the front orb again every turn"),
        (("CAPACITOR", "BALL_LIGHTNING"), "More orb slots for the orbs Ball Lightning makes"),
        (("CAPACITOR", "DEFRAGMENT"), "More orbs, more focus"),
        (("DEFRAGMENT", "BALL_LIGHTNING"), "Focus scales the orbs"),
        (("DEFRAGMENT", "LOOP"), "Focus scales the orb Loop triggers"),
        (("BIASED_COGNITION", "LOOP"), "Focus scales the orb Loop triggers"),
        (("LIGHTNING_ROD", "BALL_LIGHTNING"), "Two lightning orb makers"),
        (("COLD_SNAP", "GLACIER"), "Frost orb makers"),
    ],
}
CURSES = {"CLUMSY", "REGRET", "DOUBT", "SHAME", "DECAY", "INJURY", "NORMALITY", "CURSE_OF_THE_BELL", "BAD_LUCK", "POOR_SLEEP", "DEBT", "FOLLY", "ENTHRALLED", "SPORE_MIND", "GREED", "ASCENDERS_BANE"}


def is_basic(card):
    return card.startswith("STRIKE_") or card.startswith("DEFEND_") or card in CURSES or card in {"BASH", "SURVIVOR", "NEUTRALIZE", "ZAP", "DUALCAST", "VENERATE", "FALLING_STAR", "BODYGUARD", "UNLEASH"}


def presence_matrix(df, items):
    idx = {x: i for i, x in enumerate(items)}
    rows, cols = [], []
    for r, (cards, relics) in enumerate(zip(df["cards"].values, df["relics"].values)):
        for x in set(cards) | set(relics):
            j = idx.get(x)
            if j is not None:
                rows.append(r); cols.append(j)
    return sp.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(len(df), len(items)))


def discover(train, chars, top_cards=90, top_relics=40, n_cc=14, n_cr=10, min_rows=400, min_pair=200, exclude=()):
    """train: finetune training snapshot rows (cards / relics as tuples). Returns {char: [(items, why, kind)]}."""
    out = {}
    skip = {frozenset(i) for i, _ in sum(CURATED.values(), [])} | {frozenset(e) for e in exclude}
    for ch in chars:
        g = train[(train["character"] == "CHARACTER." + ch) & (train["floor"] >= 25)]
        n = len(g)
        counts_c = pd.Series([x for t in g["cards"] for x in set(t)]).value_counts()
        counts_r = pd.Series([x for t in g["relics"] for x in set(t)]).value_counts()
        cards = [x for x in counts_c.index if counts_c[x] >= min_rows and counts_c[x] < 0.9 * n and not is_basic(x)][:top_cards]
        relics = [x for x in counts_r.index if counts_r[x] >= min_rows and counts_r[x] < 0.85 * n][:top_relics]
        items = cards + relics
        P = presence_matrix(g, items)
        co = (P.T @ P).toarray()
        cnt = np.diag(co).copy()
        lift = co * n / np.outer(cnt, cnt)
        found = {"cc": [], "cr": []}
        for a, b in itertools.combinations(range(len(items)), 2):
            if co[a, b] < min_pair or frozenset((items[a], items[b])) in skip:
                continue
            kind = "cc" if a < len(cards) and b < len(cards) else "cr" if (a < len(cards)) != (b < len(cards)) else None
            if kind:
                found[kind].append((lift[a, b], items[a], items[b], int(co[a, b])))
        sel = []
        for kind, k, label in [("cc", n_cc, "card + card"), ("cr", n_cr, "card + relic")]:
            for lf, a, b, m in sorted(found[kind], reverse=True)[:k]:
                sel.append(((a, b), f"discovered {label}: lift {lf:.1f}, {m} rows", f"discovered_{kind}"))
        out[ch] = sel
    return out


def null_pairs(train, chars, exclude, n=25, seed=0):
    rng = np.random.default_rng(seed)
    out = {}
    taken = {frozenset(e) for e in exclude}
    for ch in chars:
        g = train[(train["character"] == "CHARACTER." + ch) & (train["floor"] >= 25)]
        counts = pd.Series([x for t in g["cards"] for x in set(t)]).value_counts()
        pool = [x for x in counts.index if counts[x] < 0.9 * len(g) and not is_basic(x)][:45]
        got = set()
        while len(got) < n:
            a, b = rng.choice(len(pool), 2, replace=False)
            p = frozenset((pool[a], pool[b]))
            if p not in taken:
                got.add(p)
        out[ch] = [(tuple(sorted(p)), "random common pair", "null") for p in sorted(got, key=sorted)]
    return out


def build(train, chars, n_null=25, seed=0):
    disc = discover(train, chars)
    listed = [i for ch in chars for i, _, _ in disc[ch]] + [i for v in CURATED.values() for i, _ in v]
    nulls = null_pairs(train, chars, listed, n_null, seed)
    rows = []
    for ch in chars:
        rows += [dict(char=ch, items=i, kind="curated", why=w) for i, w in CURATED.get(ch, [])]
        rows += [dict(char=ch, items=i, kind=k, why=w) for i, w, k in disc[ch]]
        rows += [dict(char=ch, items=i, kind=k, why=w) for i, w, k in nulls[ch]]
    return rows
