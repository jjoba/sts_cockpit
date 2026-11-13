'''
Checks that a deck scored at floor 16 versus 17 (and across the other boss floors) differs only through the floor and boss inputs, as the Run page assumes when it scores
offers on the next boss. Run from the project root: python ui/server/check_boss_floors.py. The page's own check of the "past boss" status is runChecks() (open it with #checks).
'''
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import engine

BOSSES = {'act1': 'Hexaghost', 'act2': 'Collector', 'act3': 'Time Eater'}
state = lambda floor, ascension: {'floor': floor, 'hp': 51, 'max_hp': 75, 'gold': 99, 'ascension': ascension, 'boss': dict(BOSSES)}
failed = 0
for ascension in (19, 20):
    for lo in (15, 16, 32, 33, 49, 50, 51):
        a, b = engine.run_state_values(state(lo, ascension)), engine.run_state_values(state(lo + 1, ascension))
        diff = {k for k in a if a[k] != b[k]}
        extra = {k for k in diff if not k.startswith('boss_')}
        ok = not extra
        failed += not ok
        print(f"A{ascension} floor {lo} vs {lo + 1}: {'pass' if ok else 'FAIL'}, differs in {sorted(diff) or 'nothing (only the floor column)'}")
        if extra:
            print('   unexpected columns:', sorted(extra))
sys.exit(1 if failed else 0)
