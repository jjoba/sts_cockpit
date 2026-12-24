# STS2 data exploration

## Pipeline (2026-11-14): new runs in, benchmarked model out

```bash
../sts_cockpit_venv/bin/python -I scripts/pipeline.py              # pull, process, retrain, evaluate, promote: whatever is out of date
../sts_cockpit_venv/bin/python -I scripts/pipeline.py --status     # what is stale and why, runs nothing
../sts_cockpit_venv/bin/python -I scripts/pipeline.py --no-pull    # reprocess and retrain the files already in data/raw
```

`scripts/pipeline.py` (docstring has every flag) runs pull -> index -> split -> preflight -> snapshots -> vocab -> support -> decisions -> train -> evaluate -> promote. Each stage records a
fingerprint (upstream fingerprints + the code that makes it + parameters) in `data/pipeline/state.json` and is skipped when nothing it depends on changed; logs are in `data/pipeline/logs/`.
- `scripts/pull_data.py` downloads only the per-patch exports whose size differs from the manifest (the server also adds late runs to old builds, so most files grow a few percent per week).
  While the static exports are down (404 since 2026-11-29) the standard way to update the data is `scripts/pull_delta.py` (big pages of 20,000 runs via `download_delta2.py`, then dedupe; `download_delta.py` with 1,000-run pages is deprecated); it is not part of `pipeline.py`. `scripts/sources.py` lists every source file; the newest copy of a name wins.
- `make_split.py index` is cached per source file (`data/index/parts`), flags modded runs (a CARD./RELIC. id with a `-`) and `split` drops them. Pretrain = builds below `--finetune-from`
  (default v0.111.0), finetune/test = that build and every later one, test = the newest 15% (by start time) of the pool. New builds therefore join the finetune/test pool on their own.
- Snapshot files are rebuilt per (split, floors) only when that split's run set changed, so the pretrain sample (the slow one) is reused until old builds change.
- `train` writes `model_objects/runs/V6_fliphard_s0_<fingerprint>.pt` (an existing file for the same fingerprint is reused). `evaluate` scores it and the production model on the NEW test set
  (every state of every test run: log loss, AUC, ECE, Brier, precision/recall/F1 at 0.5, plus picks, copies, upgrades and the extra-copy audit) into `model_objects/bench/pipeline_<name>/`.
- `promote` copies the candidate to `model_objects/production/current.pt` (+ `current.json`: metrics, data counts, fingerprints) if its mean every-state log loss over the three heads is within
  `--tol` (0.002) of production's; the previous model goes to `production/archive/`. Use `--promote never|always` to override.
- Production model: V6 (act bosses) + upgrade flip penalty + hard cap of one copy for the five powers that cannot stack (`data/bench/hard_caps.json`, from the game code by `stack_check.py`).
- **Game patches.** `builds` flags every new build, new card/relic ids (a build with 3+ ids no earlier build had is an epoch start) and characters the model does not know; with
  `--finetune-from auto` the finetune/test pool moves to the newest epoch once it has `--min-epoch-runs` (40,000) runs, older builds become pretrain. `bosses` checks the seed -> boss
  rebuild on each build before it labels anything: `scripts/boss_rules.json` records, per build, which rule set (an `act_defs_<version>.json` generated from that game version) works,
  how many acts' bosses match the logged ones (`valid_through`), the rates and the history; `act_bosses.py` only labels builds and acts that passed, the rest are blank (unknown). A build that
  fails needs new rules: `gen_act_defs.py` on the new install, `boss_rules.py add-rules`, rerun the pipeline (it rechecks). `python -I scripts/boss_rules.py status` prints the registry.
  Not automatic: new characters (the model has five), balance changes that add no ids (set `"epoch_start": true` on the build in `boss_rules.json`), `hard_caps.json` for new power cards
  (`stack_check.py` needs the game install).
- Seen on 2026-11-14: v0.113.0 exists in the manifest (new character FOOL, 78 new cards, 4 relics); 27 older builds grew 3-5% since 2026-11-07 (about 9.8 GB to pull).

## Source
Spire Codex community run export (no license or terms stated on its developer page; check before publishing anything built on it).
- Manifest (checked 2026-11-07): `https://spire-codex.com/api/exports/runs/manifest`, 2,655,437 runs, 9.2 GB gzipped JSONL, rebuilt daily, SHA-256 per file.
- Full file: `https://spire-codex.com/exports/runs-latest.jsonl.gz`; per patch: `/exports/runs-{version}.jsonl.gz`.
- Paged: `GET /api/exports/runs?limit=1000&start=<ISO>&end=<ISO>`, 120 credits per hour, one page costs 1. The next cursor is in the `x-next-cursor` response header. The body is gzip even when saved as `.jsonl`; use `curl --compressed` or `gunzip`.
- The `version=` form of the paged call returned HTTP 504 when tried; the `start`/`end` window worked.

## Sample
`data/sample/runs_2026-11-01_window_page1.jsonl` (gitignored): first 1,000 runs submitted from 2026-11-01. Mixed builds (545 v0.107.1, 394 v0.111.0, rest older), not a single patch.

`python -I scripts/profile_sample.py data/sample/runs_2026-11-01_window_page1.jsonl`

## What a run holds (schema versions 8 to 10)
Run level: `acts`, `ascension`, `build_id`, `game_mode` (standard / daily / custom), `modifiers`, `win`, `was_abandoned`, `killed_by_encounter`, `seed`, `start_time`, `player_token` (pseudonymous, null on about 77% of the sample).
Per player: `character`, final `deck` (card id, `current_upgrade_level`, `floor_added_to_deck`), `relics` (with floor added), `potions`.
Per map point (`map_point_history`, one list per act): `map_point_type`, `rooms`, and per player `current_hp`, `max_hp`, `current_gold`, `card_choices`, `cards_gained`, `upgraded_cards`, `relic_choices`, `event_choices`, `rest_site_choices`, `potion_choices`, `ancient_choice`, damage taken, gold flow.

So the floor-by-floor deck, HP and gold the SC1 model needs can be rebuilt, and HP and gold are recorded directly (in SC1 they had to be added in v24).

## Sample profile (1,000 runs)
- 505 solo, 246 two-player, 180 three-player, 69 four-player. 936 standard, 46 daily, 18 custom; 99 runs have modifiers.
- 234 wins, 186 abandoned. Solo standard win rate excluding abandoned: 22.6%.
- Ascension 0 to 10 only (A10: 305 runs, A0: 151).
- Solo characters: Regent 118, Silent 114, Defect 105, Ironclad 91, Necrobinder 77.
- Map history has up to 17 points per act (an Ancient room opens each act).

## Open questions
- Ascension tops out at 10, so there is no A20 equivalent to finetune on.
- Co-op runs (about half the sample) have several decks per run; solo-only is the clean start.
- Balance changes every few weeks, so the training unit should probably be a build or a set of close builds.
- Run-level labels: `win` plus `killed_by_encounter`/act reached give act and final-boss milestones, as in SC1.

## Delta pull, 2026-11-13
Manifest rebuilt 2026-11-13T02:39:16Z: 2,768,599 runs (was 2,655,437 on 2026-11-07). Rather than re-download 9.6 GB of per-patch files, the new runs were paged with `scripts/download_delta.py` into `data/delta_2026-11-07_to_11-13/` (117 pages, 117,000 runs, all unique by `run_hash`; includes a few hours of overlap with the old export before 2026-11-07T01:52Z, so dedupe against `data/raw` by `run_hash`).
Incomplete: the API credit limit (120/hour) hit 429 with a ~23 h `retry-after` after page 117. Remaining window: cursor `MjAyNi0xMS0xM1QwMTo0ODo1OC4xMjQwMDB8MmM0NjNhZTE4OGNjN2I1OA==` (2026-11-13T01:48:58Z) to 2026-11-13T02:39:16Z, a few thousand runs. The script cannot resume from a cursor yet. New manifest: `data/raw/manifest_2026-11-13.json`.

### Dedupe and resume (2026-11-13)
- `scripts/dedupe_delta.py RAWDIR DELTADIR OUT` drops delta runs whose `run_hash` is already in `data/raw/runs-*.jsonl.gz` (or repeated within the delta). Result: 117,000 delta runs, 115,146 kept, 1,854 dropped. Output: `data/delta_2026-11-07_to_11-13_new_only.jsonl.gz` (398 MB). The raw files held 2,654,893 distinct hashes against 2,655,437 runs in the old manifest.
- `scripts/download_delta.py OUTDIR START END [RESUME_CURSOR]` now takes an optional cursor and continues page numbering after the pages already in OUTDIR (syntax-checked, not yet run).
- Still missing: 2026-11-13T01:48:58Z to 02:39:16Z (size unknown: the counts do not pin it down, since 2,654,893 + 115,146 = 2,770,039 already exceeds the manifest's 2,768,599; the old raw files may have hash-less or repeated runs, so the gap could be zero). The paged API was rate-limited (429, retry-after about 23 h) after the cursor in the section above. The static per-patch files are an alternative.

### Gap check and compliant downloader (2026-11-13)
- Downloaded the static `runs-v0.111.0.jsonl.gz` to `data/raw_2026-11-13/` (SHA-256 and size match the manifest) and compared run hashes with `scripts/find_missing.py`: 417,571 runs, **1,547 in neither the old raw files nor the delta**. Those are in `data/missing_from_delta.jsonl.gz`. Together with `data/delta_2026-11-07_to_11-13_new_only.jsonl.gz` this brings the local set up to the 2026-11-13 manifest for v0.111.0 (other builds' late additions, if any, are not covered).
- `scripts/download_delta.py` is rewritten to respect the API limit (120 credits per hour, 1 per page): reads `x-ratelimit-remaining`/`reset`, keeps 10 credits in reserve, caps pages per run with `--budget` (default 100), never retries on 429 and instead prints the resume command with `retry-after`, and makes no probe calls. The first version hit the limit because it spent about 120 credits in one run and a few more on probes.
- For anything large, use the static per-patch files (`scripts/download_runs.py`), which are not credit-limited.

## Boss seeds rebuilt from the game code (2026-11-14)
`scripts/act_bosses.py` rebuilds the act themes and bosses (also hallway fights, elites and the A10 second act 3 boss) from the seed string, so the boss is known for runs that died before reaching it. Unlike sts1 (where the rules were recalled), these were read from the game's own code: `scripts/il_dump.py` dumps the IL of `sts2.dll` (v0.111.0 install), `scripts/gen_act_defs.py` writes `scripts/act_defs_v0.111.0.json` from it. Rules are in the module docstring.
- Seed: XxHash64 of the canonical seed string; streams are MegaRandom (xoshiro256**, splitmix64 init) seeded with `seed hash + XxHash64(stream name)`. The act theme is the first draw of `act_selection`; the rooms come from one `up_front` stream: 232 draws, then per act an event shuffle, weak and regular hallway fights, 15 elites and the boss, all through a weighted bag with tag-rejection redraws (the redraws are why the boss position moves per seed).
- Check (`scripts/validate_act_bosses.py`, `data/bench/act_bosses_validation.csv`, solo runs, 4,000 per build): **v0.109.0 to v0.111.0** theme 99%, A10 act 1/2/3 boss 97.4-99.5%, A3-9 90-97%, A0-2 65-79% (the game shows not-yet-seen bosses first, which depends on the player's history, as in sts1). **v0.108.0 and older: chance level**; those builds use a different generator and string hash that is not in this DLL (the `old` seed prefix keeps only the old hash, and it does not reproduce them with MegaRandom). Next step for them: the older `sts2.dll` from a Steam beta branch.
- Residual misses at A3+ are probably players with locked epochs (smaller event pool, so later draws shift) and the 1% of themes forced to Underdocks for players who have not discovered it. Co-op is modelled (one fewer room) but unchecked: the run table is solo only.
- Why the earlier attempt failed: it guessed the generator (System.Random) and string hashes (djb2 with the wrong start value, FNV, CRC, MD5), none of which the game uses in v0.109+, and it pooled all builds, so even the right hypothesis would have been diluted by builds on a different algorithm. `scripts/dotnet_rng.py` is superseded.
- **In the snapshots (2026-11-14):** `make_snapshots.py` now appends `boss1, boss2, boss3, boss3b` (rebuilt from the seed via `act_bosses.rebuilt_boss_labels`, same value on every row of a run, boss3b = A10+ second act 3 boss). They are `''` for runs that cannot be rebuilt (before v0.109.0, modded, co-op, `old` seeds): treat as unknown, and do not train a boss input on them as if they were a fourth boss. Existing `data/snapshots/*.csv.gz` were NOT regenerated and do not have the columns yet; rebuild with `scripts/make_snapshots.py` (readers use column names, so the extra columns are safe).
