"""Held potions of a run, rebuilt floor by floor, for the V10 potion inputs.

potion_events(r) -> (events, amb): events = [(floor, +1 | -1, potion id without POTION.)] in replay order, amb = the first floor whose events were inconsistent with the inventory (None if never).
A snapshot row at floor f holds the potions after applying the events of floors < f (the state on ARRIVING at f); within a floor, uses and discards come first (a potion used in the floor's fight
is gone before its reward screen), then pickups (potion_choices with was_picked, and bought_potions).

The log is NOT a complete record of the inventory (outstanding_experiments.md, Potions, 2026-12-03): a potion can leave the inventory with no use or discard logged (strongest for the potions
usable off the map, Fruit Juice and Blood Potion; about 5% of the others), and long runs have more chances for it. It is detectable only when it shows up as
  * a use or discard of a potion the replay does not hold, or
  * a pickup or purchase while the replay already holds as many potions as the slots allow (cap at that floor: the final max_potion_slot_count, minus 2 before Potion Belt was held).
amb is the first floor where either happens; rows with floor > amb are masked as 'potions unknown' (compare_v1_v5.pot_block). Nothing is reconciled or guessed: the held set is never changed
to fit the final list. On 6,000 runs, runs with no detected inconsistency match their final potion list 96.8% of the time, and 83.5% of floor rows precede the first one.
"""
BELT = "RELIC.POTION_BELT"
BELT_SLOTS = 2


def potion_events(r):
    p = r["players"][0]
    final_cap = p.get("max_potion_slot_count")
    belt_floor = next((x.get("floor_added_to_deck", 0) for x in p["relics"] if x["id"] == BELT), None)
    held, events, amb, floor = [], [], None, 0
    for act in r["map_point_history"]:
        for pt in act:
            floor += 1
            s = pt["player_stats"][0]
            cap = None
            if final_cap is not None:   # held from the floor after it was added (relics: floor_added_to_deck < f)
                cap = final_cap - (BELT_SLOTS if belt_floor is not None and belt_floor >= floor else 0)
            for u in (s.get("potion_used") or []) + (s.get("potion_discarded") or []):
                if u in held:
                    held.remove(u); events.append((floor, -1, u.replace("POTION.", "")))
                elif amb is None:
                    amb = floor
            adds = [c["choice"] for c in (s.get("potion_choices") or []) if c.get("was_picked")] + list(s.get("bought_potions") or [])
            for a in adds:
                if cap is not None and len(held) >= cap and amb is None:
                    amb = floor
                held.append(a); events.append((floor, 1, a.replace("POTION.", "")))
    return events, amb
