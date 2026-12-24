# UI catalog is out of date (note, 2026-12-11)

`ui/server/data/catalog.json` is built by `ui/server/build_catalog.py` from `data/defs/entities_eng` (game definitions of about **v0.111.0**; `data/defs/beta_v0.111.0`) plus the model vocabulary. The models are NOT affected (their vocabulary comes from the run data); only the picker in the UI is.

## What is missing today
- **Every Fool card** (Strike, Defend, Foolish Shot and the rest; Fool joined in v0.113.0): Fool decks cannot be built in the picker.
- **Beta-build relics** the models know and 60-70% of v0.113 to v0.115 states hold: Song Bow, Wuppy, Exercise Mat, Storyteller, Ocarina, Mighty Wings, Byrdine, Fertilizer, Obsidian Vice, Thumbscrew, Tormentous Collar, Whittling Knife, Twine, Conductors Baton, Bizarre Lamp, Bath Robes, Bath Towel. Also Dowsing Rod and Neow's Sacrifice (since v0.109.0), and the Emerald / Ruby / Sapphire keys (rare).
- Other cards added since v0.111.0 (about 125 card ids in the V12 vocabulary were not in the catalog), and anything new in **v0.115** (cards changed or added for Fool and Necrobinder; the models cannot know the new values until retrained on v0.115 data, see below).
- Doormaker is listed for act 3 under "builds before v0.105.0" (added 2026-12-08); the page does not yet hide it for later builds.

## What to do
1. Get the current game definitions (v0.113 to v0.115 at least): the same export that produced `data/defs/entities_eng`. They are not on this machine; a web search found no usable list (two wiki pages returned 403, a third lists 296 relics as of 18 Nov, the v0.111 count).
2. Re-run `ui/server/build_catalog.py` against them. Check that `inm` ("in the model") is computed against the current vocabulary (`data/v12_vocab.json`, or the vocabulary stored in the production model), not the old one.
3. The vocabulary was cleaned on 2026-12-11 (mod / test ids removed, `scripts/mod_ids.py`: V12 retrains from this date have about 327 relics and 637 cards); the production 12.0.0 models still hold the old 418 / 652. Cards or relics the model does not know are shown as "not in model" and scored as absent.
4. For a state in a build newer than the model's last build, `engine_v12.py` uses the last era; once a model with the v0.115 era is promoted, add v0.115.0 to the build picker (the list comes from the model vocabulary's builds, which needs 3,000 training runs per build; v0.115 uses its era only until then).

## Evidence for which relics are real (first and last build seen in the run index)
First seen in v0.113.0 and present in every beta build since (clearly real, introduced in the beta): Bath Robes, Bath Towel, Bizarre Lamp, Byrdine, Conductors Baton, Exercise Mat, Fertilizer, Mighty Wings, Obsidian Vice, Ocarina, Song Bow, Storyteller, Thumbscrew, Tormentous Collar, Twine, Whittling Knife, Wuppy (800 to 63,000 runs each). Dowsing Rod and Neow's Sacrifice: v0.109.0 on (10,000+ runs). Tiny and old (2 to 86 runs each, a few old main builds only; unverified, probably test or removed content): Anvil Shard, Ashen Heart, Butterfly Print, Camellia Greeting, Comet Tail, Conductive Claw, Enchanters Table, Endless Loop, Keepers Gift, Knife Belt, Rugged Gauntlet, Scorpion Stinger, Shadow Gem, Shock Egg, Star Chart, White Ribbon.
