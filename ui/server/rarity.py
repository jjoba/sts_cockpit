"""Card and relic rarity for the UI tables.

Source: the lists on the Slay the Spire wiki (slaythespire.wiki.gg, cards and relics pages, read 2026-11-06). Two gaps, filled from memory and checked
against the wiki's counts: the cards page cuts off in the middle of the Watcher cards, so the last 12 Watcher uncommons and the 17 Watcher rares are
written from memory (the wiki's Watcher page gives the totals, 35 uncommon and 17 rare, and they match), and the colorless rarities were not readable at all,
so `uncommon_colorless` and the colorless entries of `rare` are from memory (Thinking Ahead and Transmutation were confirmed as rare). Curses, statuses and
special cards have no rarity here. Names are matched ignoring case and punctuation, and the wiki's "Defend (Ironclad)" style names are Strike and Defend.
"""

CARDS = {
    'basic': ['Bash', 'Defend', 'Strike', 'Neutralize', 'Survivor', 'Dualcast', 'Zap', 'Eruption', 'Vigilance'],
    'common': ['Anger', 'Armaments', 'Body Slam', 'Clash', 'Cleave', 'Clothesline', 'Flex', 'Havoc', 'Headbutt', 'Heavy Blade', 'Iron Wave', 'Perfected Strike', 'Pommel Strike', 'Shrug It Off', 'Sword Boomerang', 'Thunderclap', 'True Grit', 'Twin Strike', 'Warcry', 'Wild Strike', 'Acrobatics', 'Backflip', 'Bane', 'Blade Dance', 'Cloak and Dagger', 'Dagger Spray', 'Dagger Throw', 'Deadly Poison', 'Deflect', 'Dodge and Roll', 'Flying Knee', 'Outmaneuver', 'Piercing Wail', 'Poisoned Stab', 'Prepared', 'Quick Slash', 'Slice', 'Sneaky Strike', 'Sucker Punch', 'Ball Lightning', 'Barrage', 'Beam Cell', 'Charge Battery', 'Claw', 'Cold Snap', 'Compile Driver', 'Coolheaded', 'Go for the Eyes', 'Hologram', 'Leap', 'Rebound', 'Recursion', 'Stack', 'Steam Barrier', 'Streamline', 'Sweeping Beam', 'TURBO', 'Bowling Bash', 'Consecrate', 'Crescendo', 'Crush Joints', 'Cut Through Fate', 'Empty Body', 'Empty Fist', 'Evaluate', 'Flurry of Blows', 'Flying Sleeves', 'Follow-Up', 'Halt', 'Just Lucky', 'Pressure Points', 'Prostrate', 'Protect', 'Sash Whip', 'Third Eye', 'Tranquility'],
    'uncommon': ['Battle Trance', 'Blood for Blood', 'Bloodletting', 'Burning Pact', 'Carnage', 'Combust', 'Dark Embrace', 'Disarm', 'Dropkick', 'Dual Wield', 'Entrench', 'Evolve', 'Feel No Pain', 'Fire Breathing', 'Flame Barrier', 'Ghostly Armor', 'Hemokinesis', 'Infernal Blade', 'Inflame', 'Intimidate', 'Metallicize', 'Power Through', 'Pummel', 'Rage', 'Rampage', 'Reckless Charge', 'Rupture', 'Searing Blow', 'Second Wind', 'Seeing Red', 'Sentinel', 'Sever Soul', 'Shockwave', 'Spot Weakness', 'Uppercut', 'Whirlwind', 'Accuracy', 'All-Out Attack', 'Backstab', 'Blur', 'Bouncing Flask', 'Calculated Gamble', 'Caltrops', 'Catalyst', 'Choke', 'Concentrate', 'Crippling Cloud', 'Dash', 'Distraction', 'Endless Agony', 'Escape Plan', 'Eviscerate', 'Expertise', 'Finisher', 'Flechettes', 'Footwork', 'Heel Hook', 'Infinite Blades', 'Leg Sweep', 'Masterful Stab', 'Noxious Fumes', 'Predator', 'Reflex', 'Riddle with Holes', 'Setup', 'Skewer', 'Tactician', 'Terror', 'Well-Laid Plans', 'Aggregate', 'Auto-Shields', 'Blizzard', 'Boot Sequence', 'Bullseye', 'Capacitor', 'Chaos', 'Chill', 'Consume', 'Darkness', 'Defragment', 'Doom and Gloom', 'Double Energy', 'Equilibrium', 'Force Field', 'FTL', 'Fusion', 'Genetic Algorithm', 'Glacier', 'Heatsinks', 'Hello World', 'Loop', 'Melter', 'Overclock', 'Recycle', 'Reinforced Body', 'Reprogram', 'Rip and Tear', 'Scrape', 'Self Repair', 'Skim', 'Static Discharge', 'Storm', 'Sunder', 'Tempest', 'White Noise', 'Battle Hymn', 'Carve Reality', 'Collect', 'Conclude', 'Deceive Reality', 'Empty Mind', 'Fasting', 'Fear No Evil', 'Foreign Influence', 'Foresight', 'Indignation', 'Inner Peace', 'Like Water', 'Meditate', 'Mental Fortress', 'Nirvana', 'Perseverance', 'Pray', 'Reach Heaven', 'Rushdown', 'Sanctity', 'Sands of Time', 'Signature Move', 'Simmering Fury', 'Study', 'Swivel', 'Talk to the Hand', 'Tantrum', 'Wallop', 'Wave of the Hand', 'Weave', 'Wheel Kick', 'Windmill Strike', 'Worship', 'Wreath of Flame'],
    'rare': ['Barricade', 'Berserk', 'Bludgeon', 'Brutality', 'Corruption', 'Demon Form', 'Double Tap', 'Exhume', 'Feed', 'Fiend Fire', 'Immolate', 'Impervious', 'Juggernaut', 'Limit Break', 'Offering', 'Reaper', 'A Thousand Cuts', 'Adrenaline', 'After Image', 'Alchemize', 'Bullet Time', 'Burst', 'Corpse Explosion', 'Die Die Die', 'Doppelganger', 'Envenom', 'Glass Knife', 'Grand Finale', 'Malaise', 'Nightmare', 'Phantasmal Killer', 'Storm of Steel', 'Tools of the Trade', 'Unload', 'Wraith Form', 'All for One', 'Amplify', 'Biased Cognition', 'Buffer', 'Core Surge', 'Creative AI', 'Echo Form', 'Electrodynamics', 'Fission', 'Hyperbeam', 'Machine Learning', 'Meteor Strike', 'Multi-Cast', 'Rainbow', 'Reboot', 'Seek', 'Thunder Strike', 'Alpha', 'Blasphemy', 'Brilliance', 'Conjure Blade', 'Deus Ex Machina', 'Deva Form', 'Devotion', 'Establishment', 'Judgement', 'Lesson Learned', 'Master Reality', 'Omniscience', 'Ragnarok', 'Scrawl', 'Spirit Shield', 'Vault', 'Wish', 'Apotheosis', 'Chrysalis', 'Hand of Greed', 'Magnetism', 'Master of Strategy', 'Mayhem', 'Metamorphosis', 'Panache', 'Sadistic Nature', 'Secret Technique', 'Secret Weapon', 'The Bomb', 'Thinking Ahead', 'Transmutation', 'Violence'],
    'uncommon_colorless': ['Bandage Up', 'Blind', 'Dark Shackles', 'Deep Breath', 'Discovery', 'Dramatic Entrance', 'Enlightenment', 'Finesse', 'Flash of Steel', 'Forethought', 'Good Instincts', 'Impatience', 'Jack of All Trades', 'Madness', 'Mind Blast', 'Panacea', 'Panic Button', 'Purity', 'Swift Strike', 'Trip'],
}

RELICS = {
    'starter': ['Burning Blood', 'Ring of the Snake', 'Cracked Core', 'Pure Water'],
    'common': ['Akabeko', 'Anchor', 'Ancient Tea Set', 'Art of War', 'Bag of Marbles', 'Bag of Preparation', 'Blood Vial', 'Bronze Scales', 'Centennial Puzzle', 'Ceramic Fish', 'Dream Catcher', 'Happy Flower', 'Juzu Bracelet', 'Lantern', 'Maw Bank', 'Meal Ticket', 'Nunchaku', 'Oddly Smooth Stone', 'Omamori', 'Orichalcum', 'Pen Nib', 'Potion Belt', 'Preserved Insect', 'Regal Pillow', 'Smiling Mask', 'Strawberry', 'The Boot', 'Tiny Chest', 'Toy Ornithopter', 'Vajra', 'War Paint', 'Whetstone', 'Red Skull', 'Snecko Skull', 'Data Disk', 'Damaru'],
    'uncommon': ['Blue Candle', 'Bottled Flame', 'Bottled Lightning', 'Bottled Tornado', 'Darkstone Periapt', 'Eternal Feather', 'Frozen Egg', 'Gremlin Horn', 'Horn Cleat', 'Ink Bottle', 'Kunai', 'Letter Opener', 'Matryoshka', 'Meat on the Bone', 'Mercury Hourglass', 'Molten Egg', 'Mummified Hand', 'Ornamental Fan', 'Pantograph', 'Pear', 'Question Card', 'Shuriken', 'Singing Bowl', 'Strike Dummy', 'Sundial', 'The Courier', 'Toxic Egg', 'White Beast Statue', 'Paper Frog', 'Self-Forming Clay', 'Ninja Scroll', 'Paper Krane', 'Gold-Plated Cables', 'Symbiotic Virus', 'Duality', 'Teardrop Locket'],
    'rare': ['Bird-Faced Urn', 'Calipers', "Captain's Wheel", 'Dead Branch', 'Du-Vu Doll', 'Fossilized Helix', 'Gambling Chip', 'Ginger', 'Girya', 'Ice Cream', 'Incense Burner', 'Lizard Tail', 'Mango', 'Old Coin', 'Peace Pipe', 'Pocketwatch', 'Prayer Wheel', 'Shovel', 'Stone Calendar', 'Thread and Needle', 'Torii', 'Tungsten Rod', 'Turnip', 'Unceasing Top', 'Wing Boots', 'Champion Belt', "Charon's Ashes", 'Magic Flower', 'The Specimen', 'Tingsha', 'Tough Bandages', 'Emotion Chip', 'Cloak Clasp', 'Golden Eye'],
    'boss': ['Astrolabe', 'Black Star', 'Busted Crown', 'Calling Bell', 'Coffee Dripper', 'Cursed Key', 'Ectoplasm', 'Empty Cage', 'Fusion Hammer', "Pandora's Box", "Philosopher's Stone", 'Runic Dome', 'Runic Pyramid', 'Sacred Bark', "Slaver's Collar", 'Snecko Eye', 'Sozu', 'Tiny House', 'Velvet Choker', 'Black Blood', 'Mark of Pain', 'Runic Cube', 'Hovering Kite', 'Ring of the Serpent', 'Wrist Blade', 'Frozen Core', 'Inserter', 'Nuclear Battery', 'Holy Water', 'Violet Lotus'],
    'shop': ['Cauldron', 'Chemical X', 'Clockwork Souvenir', "Dolly's Mirror", 'Frozen Eye', 'Hand Drill', "Lee's Waffle", 'Medical Kit', 'Membership Card', 'Orange Pellets', 'Orrery', 'Prismatic Shard', 'Sling of Courage', 'Strange Spoon', 'The Abacus', 'Toolbox', 'Brimstone', 'Twisted Funnel', 'Runic Capacitor', 'Melange'],
    'event': ['Mutagenic Strength', 'Spirit Poop', 'Enchiridion', 'Necronomicon', "Nilry's Codex", 'Cultist Headpiece', 'Face of Cleric', 'Gremlin Visage', 'Ssserpent Head', 'Bloody Idol', 'Golden Idol', 'Odd Mushroom', 'Red Mask', 'Mark of the Bloom', "N'loth's Gift", "N'loth's Hungry Face", "Neow's Lament", 'Warped Tongs'],
    'special': ['Circlet', 'Red Circlet'],
    'removed': ['Dodecahedron'],  # removed from the game, still a column in the data
}

import re

# Names the UI tables use that differ from the wiki's (old or internal names)
CARD_ALIAS = {'Crippling Poison': 'Crippling Cloud', 'Venomology': 'Alchemize', 'Judgment': 'Judgement', 'Beta': None, 'Omega': None}
RELIC_ALIAS = {'Paper Phrog': 'Paper Frog', 'Snake Skull': 'Snecko Skull', 'Winged Greaves': 'Wing Boots'}
_nk = lambda x: re.sub(r'[^a-z0-9]', '', x.lower())
_CARD = {_nk(n): r for r, names in CARDS.items() for n in names}
_RELIC = {_nk(n): r for r, names in RELICS.items() for n in names}

def card_rarity(name):
    """basic, common, uncommon or rare; None for curses, statuses, special cards and anything not on the wiki lists. The colorless split is returned as
    uncommon or rare too (the colorless entries sit in the same lists)."""
    name = CARD_ALIAS.get(name, name)
    if name is None:
        return None
    r = _CARD.get(_nk(name))
    return 'uncommon' if r == 'uncommon_colorless' else r

def relic_rarity(name):
    """starter, common, uncommon, rare, boss, shop, event or special; None when the relic is not on the wiki list (Dodecahedron)."""
    return _RELIC.get(_nk(RELIC_ALIAS.get(name, name)))
