"""Enchantments of a run, dated to a floor, for the snapshot rows (card enchantment inputs).

enchant_entries(r) -> [(card_id, enchantment_id, from_floor)]: one entry per enchanted card of the FINAL deck. from_floor is the floor of the map point whose
`cards_enchanted` names the card (id, floor_added_to_deck, enchantment), or the floor the card was added when it arrived already enchanted (a reward or shop card
that carried it). A snapshot row at floor f holds the entry when from_floor < f (the same rule as deck_at: state on ARRIVING at f), or f == 1 and from_floor == 1.
Cards removed or transformed after being enchanted are not in the final deck and are not listed (small bias, see outstanding_experiments.md).
Mod content (ids containing '-' such as LIMITLESS-MULTI_ENCHANTMENT) is dropped: modded runs go to pretraining in this pipeline.
"""
import collections


def enchant_entries(r, amounts=False):
    events = collections.defaultdict(list)  # (card id, added floor, enchantment id) -> [event floors]
    floor = 0
    for act in r["map_point_history"]:
        for pt in act:
            floor += 1
            for ce in pt["player_stats"][0].get("cards_enchanted", []) or []:
                c = ce.get("card", {})
                events[(c.get("id"), c.get("floor_added_to_deck", 1), ce.get("enchantment"))].append(floor)
    out = []
    for c in r["players"][0]["deck"]:
        e = c.get("enchantment")
        if not e or "-" in e["id"]:
            continue
        added = c.get("floor_added_to_deck", 1)
        ev = events.get((c["id"], added, e["id"]))
        t = (c["id"].replace("CARD.", ""), e["id"].replace("ENCHANTMENT.", ""), ev.pop(0) if ev else added)
        out.append(t + (e.get("amount", 1),) if amounts else t)
    return out


def held(entries, f):
    return [(c, e) for c, e, ff in entries if ff < f or (f == 1 and ff == 1)]
