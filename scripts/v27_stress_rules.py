'''
Game-logic rules for the v27 thin / rare deck stress set (scripts/v27_stress.py). A DRAFT list, meant to be edited: each rule says what removing ONE copy of a target card
should (not) do in decks that satisfy a precondition, judged in logit units of the head for the act the row is in, with a tolerance TOL.

    expect = 'not_harmful'  removing the card must not HELP by more than TOL (the card is at worst neutral here)      violation: delta > +TOL
    expect = 'not_useful'   removing the card must not HURT by more than TOL (the card is dead or a liability here)   violation: delta < -TOL

Names are base card / relic column names (the _u column of a card counts as the same card). `present_any`: at least one of these must be held, `absent`: none of these may be
held (cards and relics both). `chars` limits the characters. Rules are deliberately one-sided: they only say what must NOT happen, never how big an effect should be.
'''

TOL = 0.25 # logits: ~1.7 points at a 8 percent head probability, ~6 points at 50 percent

STRENGTH_SRC = ['inflame', 'spotweakness', 'demonform', 'flex', 'vajra', 'girya']
STATUS_SRC = ['wildstrike', 'recklesscharge', 'powerthrough', 'immolate']
BLOCK_SKILLS = ['flamebarrier', 'impervious', 'shrugitoff', 'ghostlyarmor', 'truegrit', 'armaments', 'secondwind', 'entrench']
CURSES = ['ascendersbane', 'regret', 'pain', 'parasite', 'doubt', 'writhe', 'normality', 'decay', 'clumsy', 'injury', 'shame', 'necronomicurse']
SHIV_SRC = ['bladedance', 'cloakanddagger', 'infiniteblades']
POISON_SRC = ['deadlypoison', 'noxiousfumes', 'bouncingflask', 'poisonedstab', 'corpseexplosion']

RULES = [
    dict(id = 'limitbreak_no_strength', chars = ['ironclad'], target = ['limitbreak'], absent = STRENGTH_SRC, expect = 'not_useful',
         note = 'Limit Break with no Strength source is dead'),
    dict(id = 'limitbreak_with_strength', chars = ['ironclad'], target = ['limitbreak'], present_any = STRENGTH_SRC, expect = 'not_harmful',
         note = 'Limit Break with a Strength source is not a liability'),
    dict(id = 'evolve_no_status', chars = ['ironclad'], target = ['evolve'], absent = STATUS_SRC, expect = 'not_useful',
         note = 'weak rule: enemies still add Dazed / Burn / Slimed, so only "not strongly positive"'),
    dict(id = 'corruption_block_skills', chars = ['ironclad'], target = ['flamebarrier', 'secondwind', 'shrugitoff', 'impervious', 'ghostlyarmor', 'feelnopain', 'darkembrace'],
         present_any = ['corruption'], expect = 'not_harmful', note = 'with Corruption every Skill is free and exhausts: these are at worst neutral'),
    dict(id = 'juggernaut_corruption_block', chars = ['ironclad'], target = ['juggernaut'], present_any = ['corruption'], absent = [], needs_block = True, expect = 'not_harmful',
         note = 'Juggernaut with Corruption and at least two block skills (the case that started this). Data audit: effect of holding Juggernaut here is -0.02 logits (CI -0.25 to +0.21), so the data neither supports nor contradicts the rule'),
    dict(id = 'curse_removal', chars = None, target = [c for c in CURSES if c != 'ascendersbane'], absent = ['bluecandle', 'omamori'], expect = 'not_useful',
         note = 'removing a curse must not cost win probability (Blue Candle / Omamori change what a curse does). Ascenders Bane is left out: every A20 deck holds it (88 percent of the old rule pairs), so the data has no decks without it. Data audit (v27_rule_audit.py): holding a curse costs about 0.3 logits'),
    dict(id = 'accuracy_no_shivs', chars = ['the_silent'], target = ['accuracy'], absent = SHIV_SRC, expect = 'not_useful', note = 'Accuracy without Shiv makers is dead'),
    dict(id = 'catalyst_no_poison', chars = ['the_silent'], target = ['catalyst'], absent = POISON_SRC, expect = 'not_useful', note = 'Catalyst without poison is dead'),
]
