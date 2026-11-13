'''
    Per row state that the cards and relics do not carry, rebuilt from the per floor lists of the raw run json: HP, max HP and gold on arriving at a floor.
    The per floor lists hold the value at the END of each floor, so arriving at floor f is entry f - 2 (floor 1 is the start of the run).
    Values are stored as int8, the model rescales them (see EXTRA_SCALES in train_model.py).
'''

from act_bosses import run_bosses

# The act bosses as one hot columns, three per act, 0 when the boss is not known (see boss_state). The act 3 second boss at A20 is not an input: the player cannot see it
BOSS_ACTS = [
    ('act1', ['boss_guardian', 'boss_hexaghost', 'boss_slime'], ['The Guardian', 'Hexaghost', 'Slime Boss']),
    ('act2', ['boss_automaton', 'boss_collector', 'boss_champ'], ['Automaton', 'Collector', 'Champ']),
    ('act3', ['boss_awakened', 'boss_timeeater', 'boss_donudeca'], ['Awakened One', 'Time Eater', 'Donu and Deca']),
]
BOSS_COLS = [c for _, cols, _ in BOSS_ACTS for c in cols]
# First floor (arriving) on which a player sees each act's boss on the map: act 1 from the start, acts 2 and 3 when the act is entered
BOSS_VISIBLE_FROM = {'act1': 1, 'act2': 17, 'act3': 34}

# Columns written after the 929 feature columns, in this order
# ascension is the ascension level (0 to 20, scaled by 1 / 20 in the network), asc_a20 flags A20 so the network can give it its own behaviour
EXTRA_COLS = ['hp_pct', 'max_hp', 'gold_25'] + BOSS_COLS + ['ascension', 'asc_a20']
EXTRA_GROUPS = {'hp': ['hp_pct', 'max_hp'], 'gold': ['gold_25'], 'boss': BOSS_COLS, 'asc': ['ascension', 'asc_a20']}

# Used when a run has no list for the value (none of the finetuning or beta runs miss them, this is a guard): about the median of finetuning rows. Unknown bosses are 0
NEUTRAL = {'hp_pct': 70, 'max_hp': 75, 'gold_25': 5, **{c: 0 for c in BOSS_COLS}, 'ascension': 20, 'asc_a20': 1} # no ascension in the run = the cockpit default, A20

# Start of a run at A20: full health, 99 gold
START_GOLD = 99

def at_floor(values, floor):
    # Value on arriving at floor, None if the list does not reach it
    if not isinstance(values, list) or floor < 2 or len(values) < floor - 1:
        return None
    v = values[floor - 2]
    return v if isinstance(v, (int, float)) else None

def boss_state(bosses, floor):
    '''One hot boss columns for a row on arriving at floor. bosses = {'act1': name, 'act2': name, 'act3': name} (names as logged, missing or None = unknown). An act's boss is
    shown from the floor its map is first seen (BOSS_VISIBLE_FROM), whether or not the run ever fought it, so the columns say nothing about how the run ended.'''
    out = {c: 0 for c in BOSS_COLS}
    for act, cols, names in BOSS_ACTS:
        name = (bosses or {}).get(act)
        if name in names and floor >= BOSS_VISIBLE_FROM[act]:
            out[cols[names.index(name)]] = 1
    return out

def ascension_state(level):
    level = int(min(max(level or 0, 0), 20))
    return {'ascension': level, 'asc_a20': int(level >= 20)}

def run_state(event, floor):
    # Returns {column: int} for EXTRA_COLS. Edited values are clipped, runs with them are moved out of finetuning anyway (process_data.is_modded)
    max_hps = event.get('max_hp_per_floor')
    max_hp = at_floor(max_hps, floor)
    hp = at_floor(event.get('current_hp_per_floor'), floor)
    gold = at_floor(event.get('gold_per_floor'), floor)

    if floor == 1:
        max_hp = max_hps[0] if isinstance(max_hps, list) and max_hps and isinstance(max_hps[0], (int, float)) else None
        hp = max_hp
        gold = START_GOLD

    out = dict(NEUTRAL)
    if max_hp is not None and max_hp > 0:
        out['max_hp'] = int(min(max(max_hp, 1), 127))
        if hp is not None:
            out['hp_pct'] = int(round(100 * min(max(hp, 0), max_hp) / max_hp))
    if gold is not None:
        out['gold_25'] = int(min(max(gold, 0), 3000) // 25)
    out.update(ascension_state(event.get('ascension_level')))
    out.update(boss_state(run_bosses(event), floor)) # the boss comes from the seed, so it is there for runs that died before the boss fight
    return out
