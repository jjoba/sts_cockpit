# Model version in the UI: read it from the registry

Source of truth: `model_objects/registry.csv` (managed by `scripts/registry.py`; `registry.py show` prints it). Do not derive the version from a file name and do not hard-code it.

## Scheme x.y.z.q (user, 2026-12-07)
- x major (breaks something: new characters or cards, new architecture), y minor (patches, hyper-parameters, activations), z new data (same recipe, retrained), q = seed number (literal, seed 0 is `.0`).
- An **ensemble has no q**: `12.0.0` is the ensemble of `12.0.0.0`, `12.0.0.1`, `12.0.0.2`. A single non-ensembled model uses the four-part form.

## What the UI should do
- Show the version of what is actually served: the ensemble row (3 parts) when an ensemble is served, the member row (4 parts) when a single model is. Since 2026-12-08 the UI serves `12.0.0` (production ensemble, `production/ensemble.json` with `"engine": "v12"`, run by `ui/server/engine_v12.py`); `11.0.0` is kept as `ensemble-v11` for comparison. The manifest carries `version`; read it from there or from the registry.
- Look the row up by `name`: the registry `name` column holds the long file name (members) or the production slot (ensembles). Display `version` (and optionally `trained` and `data_through`), never the long name.
- Fit numbers for an "about this model" panel come from the same row: `train_ll_*`, `val_ll_*` (log loss per head, act1 / act2 / win) and `*_brier_mean`; `fit_note` says how they were computed. Legacy rows (9.x, 11.x) are on their own val sets and are NOT comparable with 12.x.
- Promotion: when a model is promoted (`promote_*`), set its registry `status` to `production (UI)` and the replaced one to `superseded by <version>`, so the UI and the registry agree.

## Pending for V12 (see outstanding_experiments.md)
Build picker, boss-mask lookup (`scripts/boss_mask.json`) with the "not enough confidence at this build or ascension for boss-specific adjustments" note, loading V12 members (`n_era`, `n_build`, `BOSSES12`), Platt calibration, then the registry status change.
